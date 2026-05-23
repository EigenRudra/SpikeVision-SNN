import os
import random
import torch
import tonic
import tonic.transforms as transforms
from tonic import DiskCachedDataset
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from train import GestureCSNN, CONFIG

LABELS=['Hand Clap','Right Hand Wave','Left Hand Wave','Right Arm CW','Right Arm CCW','Left Arm CW','Left Arm CCW','Arm Roll','Air Drums','Air Guitar','Other']

def load_environment():
	device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
	size=tonic.datasets.DVSGesture.sensor_size
	tWidth=int(size[0]*CONFIG["factor"])
	tHeight=int(size[1]*CONFIG["factor"])

	test_transform=transforms.Compose([
		transforms.Denoise(filter_time=10000),
		transforms.Downsample(sensor_size=size,target_size=(tWidth,tHeight)),
		transforms.ToFrame(sensor_size=(tWidth,tHeight,2),n_time_bins=CONFIG["Tsteps"])
	])

	test_base=tonic.datasets.DVSGesture(save_to=CONFIG["data_dir"],transform=test_transform,train=False)
	test_set=DiskCachedDataset(test_base,cache_path=os.path.join(CONFIG["cache_dir"],'test'))
	net=GestureCSNN(beta=CONFIG["beta"]).to(device)
	path=CONFIG["save_path"]

	if os.path.exists(path):
		net.load_state_dict(torch.load(path,map_location=device))
		net.eval()
	else:
		print(f"Warning: {path} not found. Running untrained model for visual test.")

	return device,test_set,net

def build_index_map(dataset):
	print("\nScanning dataset...")
	index_map={i: [] for i in range(len(LABELS))}
	for i in range(len(dataset)):	#Grouping indices by target gesture
		_,target=dataset[i]
		index_map[int(target)].append(i)
	return index_map

def visualize_sample(device,dataset,net,sampleIdx):
	data,target=dataset[sampleIdx]
    
	# Run the model to get the prediction
	dataT=torch.tensor(data,dtype=torch.float32).unsqueeze(1).to(device)	#data tensor
	with torch.no_grad():
		spkRec,_=net(dataT)
		_,predicted=spkRec.sum(dim=0).max(1)
		prLabel=LABELS[predicted.item()]
        
	acLabel=LABELS[int(target)]
	print(f"\n--- Results for Video #{sampleIdx} ---")
	print(f"Actual:\t\t{acLabel}")
	print(f"Predicted:\t{prLabel}")
	if acLabel==prLabel:
		print("Status:\t\tSUCCESS")
	else:
		print("Status:\t\tFAILURE")

	fig,ax=plt.subplots(figsize=(6,6))
	ax.axis('off')
	
	#WIndow title
	fig.canvas.manager.set_window_title(f"SNN Viz: {acLabel} vs {prLabel}")
	ax.set_title(f"Actual: {acLabel} | Predicted: {prLabel}",fontsize=14)

	im=ax.imshow(data[0,0]-data[0,1],cmap='bwr',vmin=-1,vmax=1)	#Frame 0 to start

	def update(frame):
		# Ploting positive spikes red and negative spikes blue
		im.set_array(data[frame,0] - data[frame,1])
		return [im]

	ani=FuncAnimation(fig,update,frames=len(data),interval=50,blit=True)
	plt.show()

def main():
	os.makedirs("outputs",exist_ok=True)
	os.makedirs("cache",exist_ok=True)
	device,testSet,net=load_environment()
	index_map=build_index_map(testSet)

	while True:
		print("\n" + "="*40)
		print(" SNN INTERACTIVE VISUALIZER ")
		print("="*40)
		for i, label in enumerate(LABELS):
			print(f"  [{i:2d}] {label}")
		print("  [ q] Quit")
		print("="*40)
 
		choice=input("Enter the number of the gesture you want to see: ").strip().lower()

		if choice=='q':
			print("Shutting down visualizer...")
			break
			
		if not choice.isdigit() or int(choice)<0 or int(choice)>=len(LABELS):
			print("\nInvalid input! Please enter a number between 0 and 10")
			continue
		trgClass=int(choice)
		indices=index_map[trgClass]

		print(f"\nFound {len(indices)} videos for '{LABELS[trgClass]}'.")
		print(f"Available dataset indices: {indices[:10]}... (showing first 10)")
		vchoice=input(f"Enter a specific index, or press 'Enter' for a random one: ").strip()
		if vchoice=="":
			sampleIdx=random.choice(indices)
			print(f"Selecting random index: {sampleIdx}")
		elif vchoice.isdigit() and int(vchoice) in indices:
			sampleIdx=int(vchoice)
		else:
			print("\nInvalid index. Returning to main menu.")
			continue
            
		visualize_sample(device,testSet,net,sampleIdx)

if __name__ == "__main__":
	main()
