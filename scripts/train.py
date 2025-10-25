from ultralytics import YOLO

# Load a pretrained YOLO11n model
model = YOLO("yolo11s.pt")

# Train the model on the COCO8 dataset for 100 epochs
train_results = model.train(
    data="D:/Lenovo/Documents/electrical_pole_cassify/data/data.yaml",  # Path to dataset configuration file
    epochs=100,  # Number of training epochs
    imgsz=640,  # Image size for training
    device="0",  # Device to run on (e.g., 'cpu', 0, [0,1,2,3])
    workers=0,  # Number of data loading workers
)



# Evaluate the model's performance on the validation set
# metrics = model.val()

# # Perform object detection on an image
# results = model("D:/Lenovo/Documents/electrical_pole_cassify/data/val/images/_-_1_-0416Z803_1_jpg.rf.b1cbba0b1dcfff93d61921e2ecd50519.jpg")  # Predict on an image
# results[0].show()  # Display results

# Export the model to ONNX format for deployment
path = model.export(format="onnx")  # Returns the path to the exported model