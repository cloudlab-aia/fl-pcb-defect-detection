import os
import argparse

from ultralytics import YOLO
import torch


class YoloUltralyticsInference:
    def __init__(self, weights_path, images_path, results_path):
        self.weights = weights_path
        self.images_path = images_path
        self.results_path = results_path
        
        #self.model = YOLO(self.weights)
        self.model = YOLO("yolo11s_generic_model.pt")
        state_dict = torch.load("global_model_round_7.pt")
        self.model.model.load_state_dict(state_dict)
        #self.model.to("cpu")
        self.i = 0
    
    def folder_image_name_list(self, folder_path):
        return [file for file in os.listdir(folder_path) if file.lower().endswith(".jpg") and os.path.isfile(os.path.join(folder_path, file))]
    
    def run_inference(self):
        print('RUN INFERENCE')
        image_names_list = self.folder_image_name_list(self.images_path)
        image_paths_list = [os.path.join(f"{self.images_path}/", image_name) for image_name in image_names_list]
        print("Before inference")
        self.results = self.model(image_paths_list, stream=True)
        print("After inference")
        print(len(image_paths_list))
        for result in self.results:
            print("Hola")
            self.i = self.i+1
            result.save(filename=f"{self.results_path}/inference_results_{self.i}.jpg")
            print(f"{self.results_path}/inference_results_{self.i}.jpg")


def main():
    parser = argparse.ArgumentParser(description="YOLO Inference")
    parser.add_argument('--weights_path', type=str, required=True, help='Weights file path')
    parser.add_argument('--images_path', type=str, required=True, help='Path to images folder')
    parser.add_argument('--results_path', type=str, required=True, help='Path where inference results will be saved')
    args = parser.parse_args()

    yolo_inference = YoloUltralyticsInference(args.weights_path, args.images_path, args.results_path)
    yolo_inference.run_inference()


if __name__ == '__main__':
    main()