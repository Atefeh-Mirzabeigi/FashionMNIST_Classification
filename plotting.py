import numpy as np
import matplotlib.pyplot as plt

def plot_raw_data_samples(train_dataset):
    plt.figure()
    fig, ax = plt.subplots(nrows=1, ncols=4,figsize=(12, 4))

    for i in range(4):
        image, label = train_dataset[i]
        image_arr = image.numpy()
        ax[i].imshow(image_arr.squeeze(), cmap='RdPu')
        ax[i].axis('off')
        ax[i].set_title(f'Label: {label}', fontsize=18)
    fig.suptitle('Four Samples from FashionMNIST dataset', fontsize = 20, y= 1.05)
    fig.tight_layout()
    fig.savefig(f'raw_data_set.svg', format='svg',bbox_inches='tight', pad_inches=0.1)


def plot_train_val_loss(train_loss, val_loss, task_name):    
    plt.figure()
    plt.plot(train_loss, label='Train Loss',color='cornflowerblue')
    plt.plot(val_loss, label='Test Loss', color= 'lightcoral')
    plt.title("Train loss vs Test loss on FashionMNIST for 20 epochs")
    plt.xlabel('Epochs')
    plt.ylabel('Cross entropy loss')
    plt.grid(True,linestyle='--', alpha=0.3)
    plt.grid(True,linestyle='--', alpha=0.3)
    plt.ylim(0,1.8)
    plt.xlim(1,15)
    plt.legend()
    plt.savefig(f'loss_train_test_{task_name}.svg', format='svg',bbox_inches='tight', pad_inches=0.1)
    
    
def plot_train_val_acc(train_acc, val_acc,task_name):   
    plt.figure() 
    plt.plot(train_acc, label='Train Accuracy(%)',color='cornflowerblue')
    plt.plot(val_acc, label='Test Accuracy(%)', color= 'lightcoral')
    plt.title("Train vs Test Average Accuracy on FashionMNIST for 20 epochs")
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.ylim(65, 100)
    plt.xlim(1,15)
    plt.grid(True,linestyle='--', alpha=0.3)
    plt.grid(True,linestyle='--', alpha=0.3)
    plt.legend()
    plt.savefig(f'acc_train_test_{task_name}.svg', format='svg',bbox_inches='tight', pad_inches=0.1)
    
    

def train_test_acc_bar_plot(acc_class_train, acc_val_class, all_train_class, all_val_class, random_class=None, task_name=None):
    plt.figure()
    train_accuracies = {}
    validation_accuracies = {}

    for key, value in acc_class_train.items():
        train_accuracies[key] = 100 * value / all_train_class[key]

    for key,value in acc_val_class.items():
        validation_accuracies[key] = 100 * value / all_val_class[key]
        
    org_class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 
                'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    sorted_class_train = sorted(list(train_accuracies.keys()))
    sorted_class_val = sorted(list(validation_accuracies.keys()))


    training_accuracies = [train_accuracies[i] for i in sorted_class_train]
    val_accuracies = [validation_accuracies[i] for i in sorted_class_val]


    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    if random_class is not None:
            
        if isinstance(random_class, int):
                target_class = org_class_names[random_class]
        else:
                target_class_n = [org_class_names[i] for i in random_class]
                target_class = ", ".join(target_class_n)
                
        class_names = [org_class_names[i] for i in sorted_class_train]

        bars = ax1.bar(class_names, training_accuracies, color='cornflowerblue')
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}',  
            ha='center', va='bottom',fontsize=14)  
        ax1.set_title('Accuracy on Train Data', fontsize=15)
        ax1.set_ylabel('Accuracy (%)', fontsize=15)
        ax1.tick_params(axis='x', labelsize=15, rotation=45)
        ax1.tick_params(axis='y', labelsize=15)
        ax1.set_ylim(0, max(training_accuracies) + 8)
        
        
        bars2 = ax2.bar(org_class_names, val_accuracies, color='lightcoral')
        for bar in bars2:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                        f'{height:.1f}',  
                ha='center', va='bottom',fontsize=14) 
        ax2.set_title('Accuracy on Test Data', fontsize=15)
        ax2.set_ylabel('Accuracy (%)', fontsize=15)
        ax2.tick_params(axis='x', labelsize=15, rotation=45)
        ax2.tick_params(axis='y', labelsize=15)
        ax2.set_ylim(0, max(val_accuracies) + 8)

        plt.suptitle(f"Per-Class Accuracy for Train and Test data on FashionMNIST, Target Class: {target_class}", fontsize=18)
        plt.tight_layout()
        fig.savefig(f'bar_plot_{task_name}.svg', format='svg',bbox_inches='tight', pad_inches=0.1)
        
        
    else:
        bars = ax1.bar(org_class_names, training_accuracies, color='cornflowerblue')
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}',  
            ha='center', va='bottom', fontsize=14) 
        ax1.set_title('Accuracy on Train Data', fontsize=15)
        ax1.set_ylabel('Accuracy (%)', fontsize=15)
        ax1.tick_params(axis='x', labelsize=15, rotation=45)
        ax1.tick_params(axis='y', labelsize=15)
        ax1.set_ylim(0, max(training_accuracies) + 8)
        

        bars2 = ax2.bar(org_class_names, val_accuracies, color='lightcoral')
        for bar in bars2:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                        f'{height:.1f}',  
                ha='center', va='bottom',fontsize=14) 
        ax2.set_title('Accuracy on Test Data', fontsize=15)
        ax2.set_ylabel('Accuracy (%)', fontsize=15)
        ax2.tick_params(axis='x', labelsize=15, rotation=45)
        ax2.tick_params(axis='y', labelsize=15)
        ax2.set_ylim(0, max(val_accuracies) + 8)

        plt.suptitle("Per-Class Accuracy for Train and Test data on FashionMNIST", fontsize=18)
        plt.tight_layout()
        fig.savefig(f'bar_plot_{task_name}.svg', format='svg',bbox_inches='tight', pad_inches=0.1)

    
def plot_collected_samples(correct_samples, class1, class2):
    plt.figure()
    class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    
    fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(16, 8))
    
    for i in range(4):
        if class1 in correct_samples and i < len(correct_samples[class1]):
            image, label = correct_samples[class1][i]
            image_arr = image.numpy()
            ax[0, i].imshow(image_arr.reshape(28,28), cmap='RdPu')
            ax[0, i].axis('off')
            ax[0, i].set_title(f'{class_names[label]} (Class {label})', fontsize=14)
        else:
            ax[0, i].axis('off')
    
    for i in range(4):
        if class2 in correct_samples and i < len(correct_samples[class2]):
            image, label = correct_samples[class2][i]
            image_arr = image.numpy()
            ax[1, i].imshow(image_arr.reshape(28,28), cmap='RdPu')
            ax[1, i].axis('off')
            ax[1, i].set_title(f'{class_names[label]} (Class {label})', fontsize=14)
        else:
            ax[1, i].axis('off')
    
    fig.suptitle(f'Correctly Predicted Samples: {class_names[class1]} vs {class_names[class2]}', 
                 fontsize=20, y=1.02)
    fig.tight_layout()
    fig.savefig(f'correct_predictions_class_{class1}_vs_{class2}.svg', 
                format='svg', bbox_inches='tight', pad_inches=0.1)
