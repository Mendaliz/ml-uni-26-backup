import torch

class SimpleFCNN(torch.nn.Module):
    def __init__(
            self, 
            channels=None,
            n_classes=10,
            activation=torch.nn.ReLU):
        super().__init__()
        ## YOUR CODE HERE
        # Define network modules in the constructor
        layers = []
        for inn_size, out_size in zip(channels[:-1], channels[1:]):
            layers.append(torch.nn.Linear(inn_size, out_size))
            layers.append(activation())
        self.backbone = torch.nn.Sequential(*layers)
        self.classifier = torch.nn.Linear(channels[-1], n_classes)
        
        
    def __forward_kernel(self, signal):
        signal = signal.reshape([signal.shape[0], -1])
        ## YOUR CODE HERE
        # Pass the signal through the modules in forward
        signal = self.backbone(signal)
        signal = self.classifier(signal)
        
        return signal

    def forward(self, batch):
        signal = batch['data']['image']
        signal = self.__forward_kernel(signal)
        
        # Put the result into the batch
        batch['signals'] = {'output': signal}
        
        # Perform postprocessing after we get the output
        self.postprocessing(batch)
        
        return batch
    
    def postprocessing(self, batch):
        
        # Take network's output from the batch
        signal = batch['signals']['output']
        
        ## YOUR CODE HERE
        signal = signal.argmax(dim=1)
        
        # Put the processed result into the batch
        batch['postprocessed'] = {'class': signal}
