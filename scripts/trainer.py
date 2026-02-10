import torch
from torch import nn
from torch.autograd import Variable
from torch.utils.data import DataLoader
from models.new_discriminator import discriminator
from models.generator import generator
from scripts.utils import Utils, Logger, from_onehot_to_int
from scripts.dataset_builder import dataset_builder, Rescale
from PIL import Image
import os
import numpy as np
import torchvision.utils as vutils
import torchvision.models as models
import librosa
import torchvision.transforms as transforms
import torch.nn.functional as F
import face_alignment
import torchaudio
from torchaudio.transforms import Vol
from skimage import io
import cv2
import mediapipe as mp

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Only show errors
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


# AUDIO: time shift
def shift_audio(audio, shift_amt=100):
    """
    Shift audio in time domain. Positive = right shift.
    Assumes audio shape [B, T]
    """
    return torch.roll(audio, shifts=shift_amt, dims=1)

# IMAGE: horizontal shift (same semantic effect)
def shift_image(image, shift_amt=10):
    """
    Shift image horizontally. Assumes image shape [B, C, H, W]
    """
    return torch.roll(image, shifts=shift_amt, dims=3)


def equivariance_loss(generator, input_audio, audio_shift=100, img_shift=10, device='cuda'):
    input_audio = input_audio.to(device)

    # Original generation
    fake_img,_,_ = generator(input_audio)

    # Apply time shift to audio
    shifted_audio = shift_audio(input_audio, shift_amt=audio_shift)

    # Generate image from shifted audio
    shifted_fake_img,_,_ = generator(shifted_audio)

    # Apply equivalent transformation to original image
    transformed_fake_img = shift_image(fake_img, shift_amt=img_shift)

    # Compare G(T(x)) vs T(G(x))
    loss = F.l1_loss(shifted_fake_img, transformed_fake_img)
    return loss


class PerceptualLoss(nn.Module):
    def __init__(self, layers=['relu3_3'], use_cuda=True):
        super(PerceptualLoss, self).__init__()
        self.vgg = self._get_vgg_features(layers)
        self.use_cuda = use_cuda
        if use_cuda:
            self.vgg.cuda()
        self.criterion = nn.MSELoss()

    def _get_vgg_features(self, layers):
        vgg = models.vgg19(pretrained=True).features.eval()
        layer_mapping = {
            'relu1_1': 0,
            'relu1_2': 2,
            'relu2_1': 5,
            'relu2_2': 7,
            'relu3_1': 10,
            'relu3_2': 12,
            'relu3_3': 14,
            'relu3_4': 16,
            'relu4_1': 19,
            'relu4_2': 21,
            'relu4_3': 23,
            'relu4_4': 25,
            'relu5_1': 28,
        }
        max_layer = max([layer_mapping[layer] for layer in layers])
        return nn.Sequential(*list(vgg.children())[:max_layer + 1]).eval()

    def forward(self, input, target):
        if self.use_cuda:
            input = input.cuda()
            target = target.cuda()
        input_features = self.vgg(input)
        target_features = self.vgg(target)
        loss = self.criterion(input_features, target_features)
        return loss


# Lip landmark indices from MediaPipe FaceMesh
#LIP_IDX = list(set([
 #   61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317,
 #   14, 87, 178, 88, 95, 185, 40, 39, 37, 0, 267, 269, 270, 409, 415, 310, 311,
 #   312, 13, 82, 81, 42, 183, 78
#]))

SELECTED_IDX = [
    # Eyes
    33, 133, 160, 159, 158, 157, 173, 246,
    362, 263, 387, 386, 385, 384, 398, 466,
    
    # Nose
    1, 6, 197, 195, 5, 4, 98, 327,
    
    # Jawline / Face outline
    *range(0, 17),   # jaw
    *range(17, 27),  # sides
    
    # Mouth
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308
]

mp_face_mesh = mp.solutions.face_mesh



def extract_lip_landmarks(image, face_mesh):
    #image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image)

    if not results.multi_face_landmarks:
        return None

    landmarks = results.multi_face_landmarks[0].landmark
    lips = [(landmarks[i].x, landmarks[i].y) for i in SELECTED_IDX]
    return np.array(lips)


# helper: convert tensor to numpy image
def tensor_to_numpy(img_tensor):
    img_np = img_tensor.permute(1, 2, 0).detach().cpu().numpy()
    img_np = (img_np * 255).astype(np.uint8)  # scale back if normalized
    return img_np


# extract mouth landmarks
def extract_landmarks_batch(images):
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)
    batch_landmarks = []
    for img in images:
        np_img = tensor_to_numpy(img)
        landmarks = extract_lip_landmarks(np_img, face_mesh)  # returns (40, 2)
        if landmarks is not None:
            batch_landmarks.append(torch.tensor(landmarks))
        else:
            # Fallback if no face detected
            batch_landmarks.append(torch.zeros((74, 2)))
    face_mesh.close()
    return torch.stack(batch_landmarks)

def compute_lip_sync_loss(real_images, fake_images):
    """
    real_images, fake_images: batches of numpy arrays [B, H, W, 3], values in 0–255
    returns: average lip MSE loss across batch
    """
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)

    losses = []

    for real_img, fake_img in zip(real_images, fake_images):
        real_img = real_img.permute(1, 2, 0).detach().cpu().numpy()
        fake_img = fake_img.permute(1, 2, 0).detach().cpu().numpy()
        real_img = real_img.astype(np.uint8)
        fake_img = fake_img.astype(np.uint8)
        real_lip = extract_lip_landmarks(real_img, face_mesh)
        fake_lip = extract_lip_landmarks(fake_img, face_mesh)

        if real_lip is not None and fake_lip is not None and real_lip.shape == fake_lip.shape:
            real_tensor = torch.tensor(real_lip, dtype=torch.float32)
            fake_tensor = torch.tensor(fake_lip, dtype=torch.float32)
            loss = F.mse_loss(real_tensor, fake_tensor)
            losses.append(loss.item())
        else:
            # You can choose to penalize missing lips or skip
            losses.append(0.0)

    face_mesh.close()

    return np.mean(losses)

class Trainer(object):
    def __init__(self, vis_screen, save_path, l1_coef, l2_coef, pre_trained_gen,
                 pre_trained_disc, batch_size, num_workers, epochs, inference, softmax_coef, equiv_coef, percept_coef, land_coef, image_size, lr_D, lr_G, audio_seconds):

        # initializing the generator and discriminator modules.
        self.generator = generator(image_size, audio_seconds*16000).cuda()
        self.discriminator = discriminator(image_size,148).cuda()

        # if pre_trained_disc is true, load the already learned parameters. Else, initialize weights randomly
        if pre_trained_disc:
            self.discriminator.load_state_dict(torch.load(pre_trained_disc))
        else:
            self.discriminator.apply(Utils.weights_init)

        # the same as with the discriminator
        if pre_trained_gen:
            self.generator.load_state_dict(torch.load(pre_trained_gen))
        else:
            self.generator.apply(Utils.weights_init)

        # initializing other parameters
        self.inference = inference
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.beta1 = 0.5
        self.num_epochs = epochs
        self.l1_coef = l1_coef
        self.l2_coef = l2_coef
        self.softmax_coef = softmax_coef
        self.equiv_coef = equiv_coef
        self.percept_coef = percept_coef
        self.land_coef = land_coef
        self.lr_D = lr_D
        self.lr_G = lr_G


        # building the data_loader
        self.dataset = dataset_builder(transform=Rescale(int(self.image_size)), inference = self.inference, audio_seconds = audio_seconds)
        self.data_loader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True,
                                      num_workers=self.num_workers)

        # defining optimizers. Keeping all the parameters from the list of Module.parameters() for which requires_grad is TRUE
        self.optimD = torch.optim.Adam(filter(lambda p: p.requires_grad, self.discriminator.parameters()), lr=self.lr_D, betas=(self.beta1, 0.999))
        self.optimG = torch.optim.Adam(filter(lambda p: p.requires_grad, self.generator.parameters()), lr=self.lr_G, betas=(self.beta1, 0.999))

        # initializing a Logger in which we will create Log files and defining the directory name in which store checkpoints.
        self.logger = Logger(vis_screen, save_path)
        self.checkpoints_path = 'checkpoints'
        self.save_path = save_path

    def train(self):

        plot_g_loss = []
        plot_d_loss = []
        # initializing some loss functions that will be used
        criterion = nn.MSELoss()
        l2_loss = nn.MSELoss()
        l1_loss = nn.L1Loss()

        print('Training...')
        for epoch in range(self.num_epochs):
            for sample in self.data_loader:

                # getting each key value of the sample in question (each sample is a dictionary)
                right_images = sample['face']
                onehot = sample['onehot']
                raw_wav = sample['audio']
                wrong_images = sample['wrong_face']
                id_labels = from_onehot_to_int(onehot) # list with the position of the youtuber which the audio in question belongs


                # defining the inputs as Variables and allocate them into the GPU
                right_images = Variable(right_images.float()).cuda()
                raw_wav = Variable(raw_wav.float()).cuda()
                wrong_images = Variable(wrong_images.float()).cuda()
                onehot = Variable(onehot.float()).cuda()
                id_labels = Variable(id_labels).cuda()
                
                #randomly transform audio to prevent mode collapse 
                import random
                if random.random() < 0.5:
                    noise_level=0.005
                    noise = torch.randn_like(raw_wav) * noise_level
                    raw_wav = raw_wav + noise
                if random.random() < 0.33:
                    raw_wav = Vol(gain=random.uniform(0.9, 1.2))(raw_wav)
                if random.random() < 0.20:
                    raw_wav = raw_wav.cpu()
                    raw_wav, _ = torchaudio.sox_effects.apply_effects_tensor(raw_wav, 16000, [["reverb", "50", "50", "100"]])
                    raw_wav = raw_wav.to('cuda')
                
                #normalizing raw wave 
                raw_wav = raw_wav - raw_wav.mean()  # Remove DC
                rms = torch.sqrt(torch.mean(raw_wav**2))
                raw_wav = raw_wav / (rms + 1e-6)

                # tensor of 64 (num of samples per batch) ones and zeros that will be used to compute D loss.
                real_labels = torch.ones(right_images.size(0))
                fake_labels = torch.zeros(right_images.size(0))

                # ======== One sided label smoothing ==========
                # Helps preventing the discriminator from overpowering the
                # generator adding penalty when the discriminator is too confident
                # =============================================
                smoothed_real_labels = torch.FloatTensor(Utils.smooth_label(real_labels.numpy(), -0.1)) # so smooth_real_labels will now be 0.9

                # allocating the three variables into GPU
                real_labels = Variable(real_labels).cuda()
                smoothed_real_labels = Variable(smoothed_real_labels).cuda()
                fake_labels = Variable(fake_labels).cuda()

                # ======= #
                # TRAIN D #
                # ======= #

                # setting all the gradients to 0
                self.discriminator.zero_grad()

                # feeding G only with wav file
                fake_images, z_vector, _ = self.generator(raw_wav)
                #print("printing fake images min max")
                #print(fake_images.min().item(), fake_images.max().item())
                # feeding D with the generated images and z vector whose dimensions will be needed
                # for the concatenation in the last hidden layer
                '''
                outputs, _ = self.discriminator(fake_images, z_vector)

                # computing D loss when feeding fake images
                fake_score = outputs # log file purposes
                fake_loss = criterion(outputs, fake_labels)

                # feeding D with the real images and z vector again
                outputs, activation_real = self.discriminator(right_images, z_vector)

                # computing D loss when feeding real images
                real_score = outputs
                real_loss = criterion(outputs, smoothed_real_labels)

                # feeding D with real images but not corresponding to the wav under training
                outputs, _ = self.discriminator(wrong_images, z_vector)
                # computing D loss when feeding real images but not the ones corresponding to the input audios
                wrong_loss = criterion(outputs, fake_labels)
                wrong_score = outputs
                '''
                
                ### calculate lip sync loss 
                
                # ========== Step 2: Extract landmarks for real and fake images ==========
                real_lm = torch.tensor(extract_landmarks_batch(right_images))  # (batch_size, 54)
                fake_lm = torch.tensor(extract_landmarks_batch(fake_images))  # (batch_size, 54)
                
                # ========== Step 3: Discriminator Forward Pass ==========
                real_out, real_sync = self.discriminator(right_images.to('cuda'), z_vector.to('cuda'), real_lm.float().to('cuda'))
                fake_out, fake_sync = self.discriminator(fake_images.to('cuda'), z_vector.to('cuda'), fake_lm.float().to('cuda'))
                fake_score = fake_out
                real_score = real_out
                # ========== Step 4: Calculate Losses ==========
                real_loss = criterion(real_out, real_labels)
                fake_loss = criterion(fake_out, fake_labels)
                
                # feeding D with real images but not corresponding to the wav under training
                outputs, _ = self.discriminator(wrong_images.to('cuda'), z_vector.to('cuda'),fake_lm.float().to('cuda'))
                # computing D loss when feeding real images but not the ones corresponding to the input audios
                wrong_loss = criterion(outputs, fake_labels)
                wrong_score = outputs
                
                # Sync Loss (Lip Sync loss) - could be MSE or contrastive loss
                sync_loss = F.mse_loss(fake_sync, real_sync.detach())
                
                if (epoch)%10 != 0 :
               	    # the discriminator loss function is the sum of the three of them
                    d_loss = real_loss + fake_loss + wrong_loss
                
                else   :                        
                    ### calculate lip sync loss 
                    landmark_loss = compute_lip_sync_loss(right_images,fake_images)  
                    d_loss = real_loss + fake_loss + self.land_coef*landmark_loss
                plot_d_loss.append(d_loss.item())
                d_loss.backward()
                #print(self.discriminator.parameters[0].grad.abs().mean())
                self.optimD.step()

                # ======= #
                # TRAIN G #
                # ======= #

                # setting all the gradients to 0
                self.generator.zero_grad()

                # feeding G only with wav file
                
                fake_images, z_vector, softmax_scores = self.generator(raw_wav)
                '''
                # feeding D with the generated images and z vector. Storing intermediate layer activations for loss computation purposes
                outputs, activation_fake = self.discriminator(fake_images, z_vector)

                # feeding D with the real images and z vector.  Storing intermediate layer activations for loss computation purposes
                _, activation_real = self.discriminator(right_images, z_vector)
                '''
		# feeding D with the generated images and z vector. Storing intermediate layer activations for loss computation purposes
                outputs, activation_fake = self.discriminator(fake_images.to('cuda'), z_vector.to('cuda'),fake_lm.float().to('cuda'))

                # feeding D with the real images and z vector.  Storing intermediate layer activations for loss computation purposes
                _, activation_real = self.discriminator(right_images.to('cuda'), z_vector.to('cuda'),real_lm.float().to('cuda'))


                activation_fake = torch.mean(activation_fake, 0)
                activation_real = torch.mean(activation_real, 0)

                # ======= Generator Loss function============
                # This is a customized loss function, the first term is the mean square error loss
                # The second term is feature matching loss, this measure the distance between the real and generated
                # images statistics by comparing intermediate layers activations
                # The third term is L1 distance between the generated and real images, this is helpful for the conditional case
                # because it links the embedding feature vector directly to certain pixel values.
                # ===========================================

                # computing first the part of the loss related to the softmax classifier after the embedding
                softmax_criterion = nn.CrossEntropyLoss()
                softmax_loss = softmax_criterion(softmax_scores, id_labels)
                
                if (epoch) % 5 != 0 :
                    g_loss = criterion(outputs, real_labels) \
                         + self.l2_coef * l2_loss(activation_fake, activation_real.detach()) \
                         + self.l1_coef * l1_loss(fake_images, right_images)\
                         + self.softmax_coef * softmax_loss
                else :
                    
                    #computing the equivariance loss i dont know currently where to add it.
                    #Example: Time Shift on Audio ↔ Horizontal Shift on Image
                    equiv_loss = equivariance_loss(self.generator,raw_wav)
                    
                    # Calculate perceptual loss
                    # Assume `fake_image` and `real_image` are [B, 3, H, W] tensors in range [0, 1]
                    perceptual_loss = PerceptualLoss(layers=['relu3_3'], use_cuda=True)
                    percept_loss = perceptual_loss(right_images, fake_images)
                    
                    ### calculate lip sync loss 
                    #landmark_loss = compute_lip_sync_loss(right_images,fake_images)  
                    
                    g_loss = criterion(outputs, real_labels) \
		                 + self.l2_coef * l2_loss(activation_fake, activation_real.detach()) \
		                 + self.l1_coef * l1_loss(fake_images, right_images)\
		                 + self.softmax_coef * softmax_loss + self.percept_coef * percept_loss + self.equiv_coef * equiv_loss   #+ self.land_coef * landmark_loss
		                 # we have seen softmax_loss starts around 2 and g_loss around 20... That's why we've scaled by 10
                         
                plot_g_loss.append(g_loss.item())
                # applying backpropagation and updating parameters.
                g_loss.backward()
                self.optimG.step()

            # store the info in the logger at each epoch
            self.logger.log_iteration_gan(epoch, d_loss, g_loss, real_score, fake_score, wrong_score)

            # storing the parameters for every 10 epochs
            output_dir = "epoch_results"
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            vutils.save_image(
        fake_images, 
        f"{output_dir}/epoch_{epoch:03d}.png", 
        #normalize=True, 
        #nrow=8
        )
            if (epoch) % 10 == 0:
            	
                Utils.save_checkpoint(self.discriminator, self.generator, self.checkpoints_path, self.save_path, epoch)
                #with torch.no_grad():
                #fake_images = generator(raw_)
                    
        
        #### plotting the loss curves 
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 5))
        plt.plot(plot_g_loss, label="Generator Loss")
        plt.plot(plot_d_loss, label="Discriminator Loss")
        plt.xlabel("Iterations")
        plt.ylabel("Loss")
        plt.title("GAN Training Losses")
        plt.legend()
        plt.grid(True)
        plt.show()
    
    def predict(self):
        print('Starting inference...')
        '''
        generator = generator(128,16000).to('cuda')
        print(generator)
        checkpoint = torch.load("/home/shweta/wav2pix/checkpoints/gen_500.pth")  # replace with actual path
        generator.load_state_dict(checkpoint)  # or adjust key as needed
        print(generator)
        generator.eval()
	'''
        starting_id = 0 # this would be the lower_bound id for the next image to be stored

        for id, sample in enumerate(self.data_loader):
            print(id)
            # id is the identifier of the batch. sample is a dictionary of 5 keys.
            right_images = sample['face']
            onehot = sample['onehot']
            raw_wav = sample['audio']
            paths = sample['audio_path']

            # retaining the right youtuber's name from the onehot vector and the id
            token = (onehot == 1).nonzero()[:, 1]
            ids = [path.split('_')[-1][:-4] for path in paths]

            txt = [self.dataset.youtubers[idx] + '_' + str(id) for idx,id in zip(token,ids)]

            if not os.path.exists('results/{0}'.format(self.save_path)):
                os.makedirs('results/{0}'.format(self.save_path))

            # storing raw_wav as a variable into the GPU
            raw_wav = Variable(raw_wav.float()).cuda()
            
            
            #normalizing raw wav
            raw_wav = raw_wav - raw_wav.mean()  # Remove DC
            rms = torch.sqrt(torch.mean(raw_wav**2))
            raw_wav = raw_wav / (rms + 1e-6)
            
            # feed the audio into the generator
            fake_images, _, _ = self.generator(raw_wav)
            
            print(fake_images.min().item(), fake_images.max().item())
            
            for image, t in zip(fake_images, txt):
                im = image.data.mul_(127.5).add_(127.5).permute(1, 2, 0).cpu().numpy()
                rgb = np.empty((self.image_size, self.image_size, 3), dtype=np.float32)
                # bgr --> rgb
                rgb[:,:,0] = im[:,:,2]
                rgb[:,:,1] = im[:,:,1]
                rgb[:,:,2] = im[:,:,0]
                im = Image.fromarray(rgb.astype('uint8'))
                im.save('results/{0}/{1}.jpg'.format(self.save_path, t.replace("/", "")[:100]))
            
            from torchmetrics.image.fid import FrechetInceptionDistance
            # Initialize FID metric
            fid = FrechetInceptionDistance(feature=2048).to('cuda')
            #right_images.to('cuda')
            #fake_images.to('cuda')
            # Assume your fake_images and real_images are in [0, 1] float format
            right_images = (right_images.clamp(0, 1) * 255).to(torch.uint8).to('cuda')
            fake_images = (fake_images.clamp(0, 1) * 255).to(torch.uint8).to('cuda')
            
            # Add real images (only once per eval or epoch)
            fid.update(right_images, real=True)

            # Add generated images
            fid.update(fake_images, real=False)

            # Compute FID score
            fid_score = fid.compute()
            
            print(f"FID score: {fid_score.item():.2f}")





