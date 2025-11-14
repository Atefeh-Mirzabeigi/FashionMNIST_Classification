import torch.nn as nn

class ClassificationNN(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        super(ClassificationNN, self).__init__()
        self.hidden_layer1 = nn.Linear(input_size, hidden_size1)
        self.hidden_layer2 = nn.Linear(hidden_size1, hidden_size2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.output_layer = nn.Linear(hidden_size2, output_size)
        
    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.hidden_layer2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.output_layer(x)
        return x
