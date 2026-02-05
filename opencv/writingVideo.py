# import the library
import os
import cv2
import matplotlib.pyplot as plt

from zipfile import ZipFile
from urllib.request import urlretrieve

from IPython.display import YouTubeVideo, display, HTML
from base64 import b64encode

import matplotlib
matplotlib.use("TkAgg")
#   %matplotlib inline

def download_and_unzip(url, save_path):
    print(f"Downloading and extracting assests....", end="")

    # Downloading zip file using urllib package.
    urlretrieve(url, save_path)

    try:
        # Extracting zip file using the zipfile package.
        with ZipFile(save_path) as z:
            # Extract ZIP file contents in the same directory.
            z.extractall(os.path.split(save_path)[0])

        print("Done")

    except Exception as e:
        print("\nInvalid file.", e)

URL = r"https://www.dropbox.com/s/p8h7ckeo2dn1jtz/opencv_bootcamp_assets_NB6.zip?dl=1"

asset_zip_path = os.path.join(os.getcwd(), f"opencv_bootcamp_assets_NB6.zip")

# Download if assest ZIP does not exists. 
if not os.path.exists(asset_zip_path):
    download_and_unzip(URL, asset_zip_path)   

source = 'race_car.mp4'  # source = 0 for webcam

capture = cv2.VideoCapture(source)

if not capture.isOpened():
    print("Error opening video stream or file")


#   Read and display one frame



ret, frame = capture.read()

plt.imshow(frame[..., ::-1])
plt.show()


"""
Write Video using OpenCV

For writing the video, you need to create a videowriter object with the right parameters.
Function Syntax

VideoWriter object = cv.VideoWriter(filename, fourcc, fps, frameSize )

where, Parameters

    filename: Name of the output video file.

    fourcc: 4-character code of codec used to compress the frames. For example, VideoWriter::fourcc('P','I','M','1') is a MPEG-1 codec, VideoWriter::fourcc('M','J','P','G') is a motion-jpeg codec etc. List of codes can be obtained at Video Codecs by FOURCC page. FFMPEG backend with MP4 container natively uses other values as fourcc code: see ObjectType, so you may receive a warning message from OpenCV about fourcc code conversion.

    fps: Framerate of the created video stream.

    frameSize: Size of the video frames.

"""

# Default resolutions of the frame are obtained.
# Convert the resolutions from float to integer.
frame_width = int(capture.get(3))
frame_height = int(capture.get(4))

# Define the codec and create VideoWriter object.
out_avi = cv2.VideoWriter("race_car_out.avi", cv2.VideoWriter_fourcc("M", "J", "P", "G"), 10, (frame_width, frame_height))

out_mp4 = cv2.VideoWriter("race_car_out.mp4", cv2.VideoWriter_fourcc(*"XVID"), 10, (frame_width, frame_height))

# Read frames and write to file

# Read until video is completed
while capture.isOpened():

    #   ret → a boolean that is True if the frame was read successfully
    #   frame → the captured frame
    ret, frame = capture.read()

    if ret:
        # Write the frame to the output files
        out_avi.write(frame)
        out_mp4.write(frame)

    # Break the loop
    else:
        break




# When everything done, release the VideoCapture and VideoWriter objects
capture.release()
out_avi.release()
out_mp4.release()

# # Change video encoding of mp4 file from XVID to h264 
# ffmpeg -y -i "race_car_out.mp4" -c:v libx264 "race_car_out_x264.mp4"  -hide_banner -loglevel error

mp4 = open("race_car_out_x264.mp4", "rb").read()
data_url = "data:video/mp4;base64," + b64encode(mp4).decode()

HTML(f"""<video width=700 controls><source src="{data_url}" type="video/mp4"></video>""")


video = YouTubeVideo("2Gju7YLfkP0", width=700, height=438)
display(video)


