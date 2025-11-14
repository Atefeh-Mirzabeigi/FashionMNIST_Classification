import torch

def train_model(model, train_loader, val_loader, optimizer, loss_function, num_epochs,target_classes):
    training_loss = []
    validation_loss = []
    accuracy_validation_total = []
    accuracy_train_total = []

    val_acc_per_class = {}
    val_all_per_class= {}

    train_acc_per_class = {}
    train_all_per_class= {}

    # these for plotting correct samples
    correct_samples = {}  
    samples_per_class = 4
    
    for epoch in range(num_epochs):
        print('epoch:', epoch+1)
        
        model.train()
        
        train_loss = 0.0
        correct_train = 0
        total_train = 0
        for train_images, train_labels in train_loader:

            train_images = train_images.reshape(train_images.shape[0], -1)
            
            predictions = model(train_images)

            loss = loss_function(predictions, train_labels)

            optimizer.zero_grad()
            
            loss.backward()
            
            optimizer.step()
            
            train_loss += loss.item()
            
            _ , predicted = torch.max(predictions, 1)
                
            total_train += len(train_labels)
                
            correct_train += (predicted == train_labels).sum().item()
            
            
            for i in range(len(train_labels)):
                    true_label = train_labels[i].item()
                    predicted_label = predicted[i].item()
                    
                    if true_label not in train_all_per_class:
                        train_all_per_class[true_label] = 0
                    train_all_per_class[true_label] += 1
                    
                    if true_label not in train_acc_per_class:
                        train_acc_per_class[true_label] = 0
                    
                    if predicted_label == true_label:
                        train_acc_per_class[true_label] += 1
        
        model.eval()  
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad(): 
            for val_images, val_labels in val_loader:
                val_images = val_images.reshape(val_images.shape[0], -1)

                predictions = model(val_images)
                
                loss = loss_function(predictions, val_labels)
                val_loss += loss.item()
                
                _ , predicted = torch.max(predictions, 1)
                
                total_val += len(val_labels)
                correct_val += (predicted == val_labels).sum().item()
                
                for i in range(len(val_labels)):
                    true_label = val_labels[i].item()
                    predicted_label = predicted[i].item()
                    
                    if true_label not in val_all_per_class:
                        val_all_per_class[true_label] = 0
                    val_all_per_class[true_label] += 1
                    
                    if true_label not in val_acc_per_class:
                        val_acc_per_class[true_label] = 0
                    
                    if predicted_label == true_label:
                        val_acc_per_class[true_label] += 1
                    
                        # For plotting
                        if (epoch == num_epochs - 1 and
                            true_label in target_classes and 
                            true_label not in correct_samples):
                            correct_samples[true_label] = []
                        
                        if (epoch == num_epochs - 1 and 
                            true_label in target_classes and 
                            len(correct_samples[true_label]) < samples_per_class):
                            correct_samples[true_label].append((val_images[i].cpu(), true_label))
        
               
        val_acc_total = round(100 * correct_val/total_val,3)
        train_acc_total = round(100 * correct_train/total_train,3)
        train_loss_ep = round(train_loss/len(train_loader),3)
        val_loss_total = round(val_loss/len(val_loader),3)
        
        
        training_loss.append(train_loss_ep)
        validation_loss.append(val_loss_total)
        accuracy_validation_total.append(val_acc_total)
        accuracy_train_total.append(train_acc_total)
        
        print(f'Training Loss: {train_loss_ep}')
        print(f'Validation Loss: {val_loss_total}')
        print(f'Train Accuracy: {train_acc_total}')
        print(f'Validation Accuracy: {val_acc_total}%\n')
        
    return {
        'train_loss': training_loss,
        'val_loss': validation_loss,
        'train_acc': accuracy_train_total,
        'val_acc': accuracy_validation_total,
        'train_per_class': train_acc_per_class,
        'all_train_per_class': train_all_per_class,
        'val_per_class': val_acc_per_class,
        'all_val_per_class': val_all_per_class,
        'correct_samples': correct_samples
    }    
