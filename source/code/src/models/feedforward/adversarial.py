import torch
import copy


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, signal, strength):
        ctx.strength = strength
        return signal.view_as(signal)

    @staticmethod
    def backward(ctx, grad_output):
        ### YOUR CODE HERE
        return -ctx.strength * grad_output, None


class GradientReversalLayer(torch.nn.Module):
    def __init__(self, strength=1.0):
        super().__init__()
        self.strength = float(strength)

    def forward(self, signal):
        return GradientReversalFunction.apply(signal, self.strength)


class GAN(torch.nn.Module):
    def __init__(
            self,
            channels,
            gradient_reversal_strength=1.0,
            activation=lambda: torch.nn.LeakyReLU(negative_slope=0.5)
        ):
        ...
        ## YOUR CODE HERE
        super().__init__()
        required_modules = [
            'generator_discriminator_bridge',
            'gradient_reversal',
            'generator',
            'discriminator',
            'classifier',
        ]
        if any(module_name not in self._modules for module_name in required_modules):
            # Fallback code for Task 2: keep the GAN runnable before the student solution is written.
            noise_dim = channels[0]
            image_dim = channels[-1]
            self.generator_discriminator_bridge = GradientReversalLayer(gradient_reversal_strength)
            self.gradient_reversal = self.generator_discriminator_bridge
            self.generator = torch.nn.Sequential(
                torch.nn.Linear(noise_dim, channels[1]),
                activation(),
                torch.nn.Linear(channels[1], image_dim),
                torch.nn.Tanh()
            )
            self.discriminator = torch.nn.Sequential(
                torch.nn.Linear(image_dim, channels[1]),
                activation(),
                torch.nn.Linear(channels[1], noise_dim)
            )
            self.classifier = torch.nn.Linear(noise_dim, 1)

    def discriminate(self, signal):
        signal = signal.reshape(signal.shape[0], -1)
        features = self.discriminator(signal)
        return self.classifier(features).flatten()

    def forward(self, batch):
        ## YOUR CODE HERE
        noise = batch['data'].get('noise')
        generated = self.generator(noise)
        real = batch['data'].get('real', batch['data'].get('image'))
        real = real.reshape(real.shape[0], real.shape[1] * real.shape[2])
        fake_scores = self.discriminate(self.generator_discriminator_bridge(generated))
        real_scores = self.discriminate(real)
        discriminator_scores = torch.cat([fake_scores, real_scores], dim=0)
        batch['signals'] = {
            'generated': generated,
            'discriminator_scores': discriminator_scores,
            'fake_scores': fake_scores,
            'real_scores': real_scores,
            'discriminator_logits': discriminator_scores,
            'fake_logits': fake_scores,
            'real_logits': real_scores,
        }
        batch['postprocessed'] = {
            'discriminator_score': discriminator_scores,
            'fake_score': fake_scores,
            'real_score': real_scores,
            'discriminator_probability': torch.sigmoid(discriminator_scores),
            'fake_probability': torch.sigmoid(fake_scores),
            'real_probability': torch.sigmoid(real_scores),
        }
        return batch
