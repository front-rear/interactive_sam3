# Interactive Video Segmentation Tool

This is an interactive video segmentation tool that uses the [Segment Anything Model 3 (SAM3)](https://github.com/facebookresearch/segment-anything).

It allows a user to select objects of interest by clicking multiple times on the first frame of a video. The tool will then automatically track and segment these objects throughout the entire video.

## Features

- **Interactive Object Selection**: Select one or more objects by clicking on them in the image.
- **Automatic Video Segmentation**: Propagates and segments masks throughout the video sequence using the SAM3 model.
- **Result Visualization**: Generates a video with the segmentation masks overlaid and a separate video containing only the masks.

## Installation

1.  **Clone the SAM3 Repository**:

    First, you need to clone the official SAM3 repository and follow its installation instructions.

    ```bash
    git clone https://github.com/facebookresearch/segment-anything-3.git
    cd segment-anything-3
    # Follow the official guide to install SAM3
    pip install -e .
    ```

2.  **Install Dependencies**:

    Install the required Python packages for this script.

    ```bash
    pip install -r requirements.txt
    ```

3.  **Download the Pre-trained Model**:

    Download the pre-trained model weights (`sam3.pt`) from the SAM3 project. Place the model file in a directory of your choice, for example, `/path/to/your/weights/`.

    *You will need to update the `CHECKPOINT_PATH` variable in the `interactive_sam3_multiclick.py` script to point to the path of your downloaded model file.*

## How to Use

1.  **Configure the Script**:

    Open the `interactive_sam3_multiclick.py` file and modify the following variables:

    - `CHECKPOINT_PATH`: The path to your downloaded `sam3.pt` model.
    - `VIDEO_PATH`: The path to the video file you want to process.

2.  **Run the Script**:

    ```bash
    python interactive_sam3_multiclick.py
    ```

3.  **Interactive Selection**:
    - A window will pop up displaying the first frame of the video.
    - Left-click one or more times on the object(s) you want to segment.
    - Press the `q`, `Enter`, or `Space` key on your keyboard to finish the selection.

4.  **View the Results**:
    - After the script has processed the entire video, it will generate two output files in the same directory as your video:
      - `VIS.mp4`: A video with the segmentation visualizations.
      - `0_MaskColor.mp4`: A video containing only the colored masks.

## License

This project is built upon SAM3. Please adhere to its license as well.
