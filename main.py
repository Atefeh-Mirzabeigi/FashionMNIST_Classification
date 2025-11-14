import numpy as np
import torch
import torch.nn as nn
from train import train_model
from model import ClassificationNN
from data_utils import load_fashion_mnist, create_data_loaders, remove_class, remove_classes_percentage
from plotting import plot_train_val_acc, plot_train_val_loss, train_test_acc_bar_plot, plot_raw_data_samples, plot_collected_samples

def main():
    config = {
        'input_size':(28*28), 
        'hidden_size1': 256, 
        'hidden_size2': 128, 
        'output_size': 10,
        'num_epochs' : 20,
        'learning_rate' : 0.0005,
        'batch_size' : 32
        }
    
    np.random.seed(42)
    torch.manual_seed(42)

    train_dataset, val_dataset = load_fashion_mnist()
    train_loader, val_loader = create_data_loaders(train_dataset, val_dataset, batch_size=config['batch_size'])
    
    plot_raw_data_samples(train_dataset)
    
    model = ClassificationNN(config['input_size'], config['hidden_size1'], config['hidden_size2'], config['output_size'])
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=1e-5)
    loss_function = nn.CrossEntropyLoss()
    
    
    # Train the model for task 1
    print( "----- Training baseline model, task 1 -----")

    t_c = np.random.choice(10, size=2, replace=False)
    target_classes = t_c.tolist()

    result_task1 = train_model(model, train_loader, val_loader, optimizer, loss_function, config['num_epochs'],target_classes)
    
    
    plot_train_val_loss(result_task1['train_loss'], result_task1['val_loss'],task_name='baseline')
    plot_train_val_acc(result_task1['train_acc'], result_task1['val_acc'],task_name='baseline')
    train_test_acc_bar_plot(result_task1['train_per_class'], result_task1['val_per_class'], result_task1['all_train_per_class'], result_task1['all_val_per_class'],task_name='baseline')
    plot_collected_samples(result_task1['correct_samples'], class1=target_classes[0], class2=target_classes[1])


    # Train the model for a scenario where one class is removed for task 2-a
    print( "----- Training after removing one class, task 2-a -----")
    
    random_class = np.random.randint(0, 10)
    classes = [i for i in range(10) if i != random_class]
    target_classes = classes[:2]
    
    filtered_data_one_class = remove_class(train_dataset, random_class)

    train_loader_2 = torch.utils.data.DataLoader(filtered_data_one_class, batch_size=config['batch_size'], shuffle=True)

    result_task2_a = train_model(model, train_loader_2, val_loader, optimizer, loss_function, config['num_epochs'],target_classes)


    plot_train_val_acc(result_task2_a['train_acc'], result_task2_a['val_acc'],task_name='rm_one_class')
    plot_train_val_loss(result_task2_a['train_loss'], result_task2_a['val_loss'],task_name='rm_one_class')
    train_test_acc_bar_plot(result_task2_a['train_per_class'], result_task2_a['val_per_class'], result_task2_a['all_train_per_class'], result_task2_a['all_val_per_class'], random_class= random_class, task_name='rm_one_class')
    plot_collected_samples(result_task2_a['correct_samples'], class1=target_classes[0], class2=target_classes[1])


    # Train the model for a scenario where 50% of the two classes' data is removed for task 2-b
    print( "----- Training after removing 50 percent of two classes data, task 2-b -----")
    
    rm_cl = random_class = np.random.randint(0, 10)
    random_classes = [random_class, rm_cl]
    target_classes = random_classes
    
    filtered_two_class = remove_classes_percentage(train_dataset, random_classes, result_task1['all_train_per_class'])

    train_loader_3 = torch.utils.data.DataLoader(filtered_two_class, batch_size=32, shuffle=True)

    result_task2_b = train_model(model, train_loader_3, val_loader, optimizer, loss_function, config['num_epochs'],target_classes)


    plot_train_val_acc(result_task2_b['train_acc'], result_task2_b['val_acc'],task_name='filter_two_classes')
    plot_train_val_loss(result_task2_b['train_loss'], result_task2_b['val_loss'],task_name='filter_two_classes')
    train_test_acc_bar_plot(result_task2_b['train_per_class'], result_task2_b['val_per_class'], result_task2_b['all_train_per_class'], result_task2_b['all_val_per_class'], random_class=random_classes,task_name='filter_two_classes')
    plot_collected_samples(result_task2_b['correct_samples'], class1=target_classes[0], class2=target_classes[1])

if __name__ == "__main__":
    main()