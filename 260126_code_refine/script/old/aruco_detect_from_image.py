import cv2
import argparse
import os
import numpy as np

p = argparse.ArgumentParser('arcuo-detctor')
p.add_argument('--image-folder')
p.add_argument('--d-thresh', default=50, type=int)
p.add_argument('--output-path')
args = p.parse_args()
#load aruco detector
aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_100)
detectParams=aruco.DetectorParameters()
detectParams.adaptiveThreshConstant=3
detectParams.adaptiveThreshWinSizeMin=10
detectParams.adaptiveThreshWinSizeMax=40
detectParams.adaptiveThreshWinSizeStep=10
detectParams.errorCorrectionRate=1
detector=aruco.ArucoDetector(aruco_dict,detectParams)


def get_image_files(directory, extensions=['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff']):
    """
    Get a list of image file names in the specified directory.

    :param directory: The path to the directory to search in.
    :param extensions: List of image file extensions to look for.
    :return: List of image file names found in the directory.
    """
    image_files = []
    for file in os.listdir(directory):
        if any(file.lower().endswith(ext) for ext in extensions):
            image_files.append(file)
    return image_files

image_files = get_image_files(args.image_folder)
for file in image_files:
  img = cv2.imread(file)
  corners,ids,rejected=detector.detectMarkers(img)

  #get com from corners
  com=[]
  for corner in corners:
      com.append(np.mean(corner[0], axis=0))

  for i, curr_id in enumerate(ids):
       # Convert the image to an array and normalize it
       image_array = np.asarray(img) / 255.0
       # Create a figure and axis to plot on
       fig, ax = plt.subplots()

       # Display the image on the axis
       ax.imshow(image_array)
       tracks[frame_count,ids[i][0],:] = [com[i][0],com[i][1]]
       ax.plot(com[i][0], com[i][1], 'ro')

  # Remove axis ticks
  ax.set_xticks([])
  ax.set_yticks([])

  plt.savefig(arg.output_path+'/'+os.path.basename(file)+'aruco.png', bbox_inches='tight', pad_inches=0)
