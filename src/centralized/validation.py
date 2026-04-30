from ultralytics import YOLO
import statistics
import torch

model = YOLO("best.pt")
state_dict = torch.load("global_model_round_7.pt")
model.model.load_state_dict(state_dict)
#model.to("cpu")

metrics = model.val(data="datasets/pcb-defect-dataset_test/global_data_test.yaml")

#print(metrics.loss)
#print(metrics.fitness)
#print(metrics.mean_results)
#print(metrics.box.r)
#print(metrics.box.map)
#print(metrics.box.map50)
#print('---')
#print(metrics.box.f1)
#print(statistics.fmean(metrics.box.f1))
"""
dir(metrics)
['__class__', '__delattr__', '__dict__', '__dir__', '__doc__', '__eq__', '__format__', '__ge__', '__getattr__', '__getattribute__', '__gt__', 
'__hash__', '__init__', '__init_subclass__', '__le__', '__lt__', '__module__', '__ne__', '__new__', '__reduce__', '__reduce_ex__', '__repr__', 
'__setattr__', '__sizeof__', '__str__', '__subclasshook__', '__weakref__', 'ap_class_index', 'box', 'class_result', 'confusion_matrix', 'curves', 
'curves_results', 'fitness', 'keys', 'maps', 'mean_results', 'names', 'plot', 'process', 'results_dict', 'save_dir', 'speed', 'task']

dir(metrics.box)
['__class__', '__delattr__', '__dict__', '__dir__', '__doc__', '__eq__', '__format__', '__ge__', '__getattr__', '__getattribute__', '__gt__', 
'__hash__', '__init__', '__init_subclass__', '__le__', '__lt__', '__module__', '__ne__', '__new__', '__reduce__', '__reduce_ex__', '__repr__', 
'__setattr__', '__sizeof__', '__str__', '__subclasshook__', '__weakref__', 'all_ap', 'ap', 'ap50', 'ap_class_index', 'class_result', 'curves', 
'curves_results', 'f1', 'f1_curve', 'fitness', 'map', 'map50', 'map75', 'maps', 'mean_results', 'mp', 'mr', 'nc', 'p', 'p_curve', 'prec_values', 
'px', 'r', 'r_curve', 'update']
"""