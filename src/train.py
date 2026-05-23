import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import snntorch as snn
from snntorch import surrogate
import snntorch.functional as SF
import tonic
import tonic.transforms as transforms
from tonic import DiskCachedDataset

#Parameters
CONFIG={
	"batch":32,
	"Tsteps":50,       
	"factor":0.5,	#Spatial factor to compress the 128x128 res to 64x64 to fit in local VRAM
	"epochs":50,
	"lr":5e-4,
	"beta":0.9,
	"data_dir":"./data",
	"cache_dir":"./cache",
	"save_path":"outputs/model.pth"
}

#Network
class GestureCSNN(nn.Module):
    def __init__(self, beta):
        super().__init__()
        spike_grad = surrogate.fast_sigmoid(slope=50)
        
        # Removed BatchNorm, kept simple Convolution and Pooling
        self.conv1 = nn.Conv2d(2, 16, kernel_size=5) 
        self.pool1 = nn.MaxPool2d(2) 
        self.lif1 = snn.Leaky(beta=0.7, spike_grad=spike_grad)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5)
        self.pool2 = nn.MaxPool2d(2) 
        self.lif2 = snn.Leaky(beta=0.85, spike_grad=spike_grad)
        
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(32 * 13 * 13, 11) 
        # Lowered the lobotomy to a gentle 20% regularization
        self.drop = nn.Dropout(0.2)    
        self.lif3 = snn.Leaky(beta=0.95, spike_grad=spike_grad)

    def forward(self, x):
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()

        spk3_rec, mem3_rec = [], []

        for step in range(x.size(0)):
            # Clean, un-normalized spatial currents
            cur1 = self.pool1(self.conv1(x[step]))
            spk1, mem1 = self.lif1(cur1, mem1)
            
            cur2 = self.pool2(self.conv2(spk1))
            spk2, mem2 = self.lif2(cur2, mem2)
            
            # Apply the 20% Dropout ONLY right before the final Linear guess
            cur3 = self.fc(self.drop(self.flatten(spk2)))
            spk3, mem3 = self.lif3(cur3, mem3)
            
            spk3_rec.append(spk3)
            mem3_rec.append(mem3)

        return torch.stack(spk3_rec), torch.stack(mem3_rec)

def main():
		os.makedirs("outputs",exist_ok=True)
		os.makedirs("cache",exist_ok=True)
		
		# Lock the random seed for perfect reproducibility
		torch.manual_seed(42)
		torch.cuda.manual_seed(42)
		
		device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
		print(f"Device: {device}")

		size=tonic.datasets.DVSGesture.sensor_size	#Original sensor size
		tWidth=int(size[0]*CONFIG["factor"])		#Target width & height
		tHeight=int(size[1]*CONFIG["factor"])

		# Training Pipeline (Chaotic)
		train_transform = transforms.Compose([
			transforms.Denoise(filter_time=10000),
			transforms.Downsample(sensor_size=size, target_size=(tWidth, tHeight)),
			transforms.ToFrame(sensor_size=(tWidth, tHeight, 2), n_time_bins=CONFIG["Tsteps"])
		])

		# Testing Pipeline (Clean)
		test_transform = transforms.Compose([
			transforms.Denoise(filter_time=10000), 
			transforms.Downsample(sensor_size=size, target_size=(tWidth, tHeight)),
			transforms.ToFrame(sensor_size=(tWidth, tHeight, 2), n_time_bins=CONFIG["Tsteps"])
		])

		#Initializing datasets
		train_base = tonic.datasets.DVSGesture(save_to=CONFIG["data_dir"], transform=train_transform, train=True)
		test_base = tonic.datasets.DVSGesture(save_to=CONFIG["data_dir"], transform=test_transform, train=False)
		
		#Caching tensors to avoid Denoise and ToFrame computation every time
		train_set=DiskCachedDataset(train_base,cache_path=os.path.join(CONFIG["cache_dir"],'train'))
		test_set=DiskCachedDataset(test_base,cache_path=os.path.join(CONFIG["cache_dir"],'test'))

		# num_workers speeds up batch loading
		train_loader= DataLoader(train_set,batch_size=CONFIG["batch"],shuffle=True,collate_fn=tonic.collation.PadTensors(batch_first=False),num_workers=2)
		test_loader= DataLoader(test_set,batch_size=CONFIG["batch"],shuffle=False,collate_fn=tonic.collation.PadTensors(batch_first=False),num_workers=2)

		net=GestureCSNN(beta=CONFIG["beta"]).to(device)
		optimizer=torch.optim.Adam(net.parameters(),lr=CONFIG["lr"],betas=(0.9,0.999),weight_decay=1e-3)
		scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
		lossFn=SF.ce_count_loss() 
    
		acc=0.0
		print("\nStarting Training Loop:")
    
		for epoch in range(CONFIG["epochs"]):
			#Training
			net.train()
			trLoss=0
			for data,targets in train_loader:
				data,targets=data.to(device),targets.to(device)
            
				spkRec,_=net(data)
				# Calculate standard classification loss
				base_loss = lossFn(spkRec, targets)
    
				# The Energy Tax: 1e-5 penalty for every spike fired across the entire network
				l1_penalty = 1e-5 * spkRec.sum()
    
				# Combined loss
				loss = base_loss + l1_penalty
            
				optimizer.zero_grad()
				loss.backward()
				optimizer.step()
				trLoss+=loss.item()
            
			#Validation
			net.eval()
			correct=0
			tot=0
			with torch.no_grad():
				for data,targets in test_loader:
					data,targets=data.to(device),targets.to(device)
					spkRec,_=net(data)
                
					# Class prediction is the neuron with the highest spike count across time
					_,predicted=spkRec.sum(dim=0).max(1)
					tot+=targets.size(0)
					correct+=(predicted==targets).sum().item()
                
			temp=correct/tot
			print(f"Epoch {epoch+1}/{CONFIG['epochs']} | Train Loss: {trLoss/len(train_loader):.4f} | Val Acc: {temp:.4f}")
			scheduler.step(temp)
        
			#Saving
			if temp>acc:
				acc=temp
				torch.save(net.state_dict(),CONFIG["save_path"])
				print(f"  -> New best model! Checkpoint saved to {CONFIG['save_path']}")

if __name__=="__main__":
	main()
