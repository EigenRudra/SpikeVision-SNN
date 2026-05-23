import os
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import tonic
import tonic.transforms as transforms
from tonic import DiskCachedDataset
from train import GestureCSNN, CONFIG

def main():
	os.makedirs("outputs",exist_ok=True)
	os.makedirs("cache",exist_ok=True)
	device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Device: {device}")

	size=tonic.datasets.DVSGesture.sensor_size
	tWidth=int(size[0]*CONFIG["factor"])
	tHeight=int(size[1]*CONFIG["factor"])

	test_transform = transforms.Compose([
		transforms.Denoise(filter_time=10000),
		transforms.Downsample(sensor_size=size,target_size=(tWidth,tHeight)),
		transforms.ToFrame(sensor_size=(tWidth,tHeight,2), n_time_bins=CONFIG["Tsteps"])
	])

	test_base=tonic.datasets.DVSGesture(save_to=CONFIG["data_dir"],transform=test_transform, train=False)
	test_set=DiskCachedDataset(test_base, cache_path=os.path.join(CONFIG["cache_dir"],'test'))
	test_loader=DataLoader(test_set, batch_size=CONFIG["batch"],shuffle=False, collate_fn=tonic.collation.PadTensors(batch_first=False),num_workers=2)
	
	net=GestureCSNN(beta=CONFIG["beta"]).to(device)
	path=CONFIG["save_path"]
    
	if not os.path.exists(path):
		print(f"Error: {path} not found. Run train.py first.")
		return
        
	net.load_state_dict(torch.load(path, map_location=device))
	net.eval()
	print("Model loaded successfully. Running evaluation on full test set...")

	#Gathering predictions
	preds=[]
	allTrg=[]

	with torch.no_grad():
		for data, targets in test_loader:
			data=data.to(device)
			spk_rec, _=net(data)
            
			#Getting the index of the neuron with highest
			_,predicted=spk_rec.sum(dim=0).max(1)
			preds.extend(predicted.cpu().numpy())
			allTrg.extend(targets.cpu().numpy())

	labels=['Hand Clap','Right Hand Wave','Left Hand Wave','Right Arm CW','Right Arm CCW','Left Arm CW','Left Arm CCW','Arm Roll','Air Drums','Air Guitar','Other']
	cm=confusion_matrix(allTrg,preds)
    
	plt.figure(figsize=(12,9),facecolor='white')
	sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=labels,yticklabels=labels)
    
	plt.xlabel('Predicted Gesture',fontsize=14,labelpad=15)
	plt.ylabel('Actual Gesture',fontsize=14,labelpad=15)
	plt.title(f'Spiking Neural Network Confusion Matrix\nAccuracy: {100*np.mean(np.array(preds)==np.array(allTrg)):.2f}%',fontsize=16,pad=20)
	plt.xticks(rotation=45,ha='right')
	plt.yticks(rotation=0)
	plt.tight_layout()
    
	final="outputs/confusion_matrix.png"
	plt.savefig(final,dpi=300,bbox_inches='tight')
	print(f"Done! Check {final}")

if __name__ == "__main__":
	main()
