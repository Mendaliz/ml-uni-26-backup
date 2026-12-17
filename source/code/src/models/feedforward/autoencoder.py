import torch

class Autoencoder(torch.nn.Module):
    def __init__(
            self,
            channels,
            activation=torch.nn.ReLU):
        ...
        super().__init__()
        self.encoder = torch.nn.Sequential(torch.nn.Linear(channels[0], channels[1]),
                                           activation(),
                                           torch.nn.Linear(channels[1], channels[2]))
        self.decoder = torch.nn.Sequential(torch.nn.Linear(channels[-1], channels[1]),
                                           activation(),
                                           torch.nn.Linear(channels[1], channels[0]))

    def __forward_kernel(self, signal):
        input_shape = signal.shape
        res = signal

        res = res.reshape([input_shape[0], input_shape[1] * input_shape[2]])
        encoded = self.encoder(res)
        decoded = self.decoder(encoded)
        decoded = decoded.reshape(signal.shape)
        return decoded

    def forward(self, batch):
        reconstructed_image = self.__forward_kernel(batch['data']['image'])
        batch['signals'] = {'reconstruction': reconstructed_image}
        return batch
