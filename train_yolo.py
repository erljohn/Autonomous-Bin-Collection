from ultralytics import YOLO

def main():
    # Load a pre-trained YOLOv8 nano model as the starting point
    # Nano is recommended for real-time edge performance
    model = YOLO('yolov8n.pt') 

    # Define the path to the dataset configuration file
    data_yaml_path = r'c:/Users/Admin/Desktop/DSP_PINGPONG/Ping Pong ball detection.v1i.yolov8/data.yaml'

    # Train the model
    # Adjust epochs and batch size according to your hardware capabilities
    print("Starting training...")
    results = model.train(
        data=data_yaml_path,
        epochs=200,  # Increased from 50 to 200 for better accuracy
        imgsz=640,  # Image size 
        batch=16,   # Increased to 16 to fully utilize RTX 3050 Ti VRAM
        name='pingpong_model_v3', # This will save results in runs/detect/pingpong_model_v3
        exist_ok=True, # Allows resuming/overwriting a previous run without crashing
        workers=4  # Increased to 4 for much faster GPU feeding (safe now that page file is increased!)
    )
    
    print("Training complete! Your model weights are saved in runs/detect/pingpong_model/weights/best.pt")

if __name__ == '__main__':
    main()
