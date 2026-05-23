"""
Lightweight PyTorch GAN scaffolding with optional learnable aerodynamic
coefficients (drag and lift). The user will fill in network layers.

Functions:
 - Generator, Discriminator: skeletons where you can add layers.
 - AeroCoefficients: holds drag and lift as fixed values or learnable nn.Parameters.
 - get_optimizers: returns Adam optimizers for networks and optionally coeffs.
 - write_training_script: emit a separate training file (takes --model-path to load this file).

Usage: import this file, construct Generator/Discriminator, optionally AeroCoefficients,
get optimizers via get_optimizers(...), then train.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
import os


class AeroCoefficients(nn.Module):
	"""Holds drag and lift coefficients.

	Args:
		drag_init (float): initial drag coefficient.
		lift_init (float): initial lift coefficient.
		learnable (bool): if True, coefficients are nn.Parameter and will be
			included in optimizer; otherwise stored as buffers (fixed values).
	"""

	def __init__(self, drag_init: float = 0.0, lift_init: float = 0.0, learnable: bool = False):
		super().__init__()
		if learnable:
			self.drag = nn.Parameter(torch.tensor(float(drag_init), dtype=torch.float32))
			self.lift = nn.Parameter(torch.tensor(float(lift_init), dtype=torch.float32))
		else:
			self.register_buffer("drag", torch.tensor(float(drag_init), dtype=torch.float32))
			self.register_buffer("lift", torch.tensor(float(lift_init), dtype=torch.float32))

	def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
		return self.drag, self.lift


class Generator(nn.Module):
	"""Generator skeleton. Replace or extend `self.net` with desired layers.

	forward(z, cond=None): z is latent vector. cond can be additional conditioning
	(e.g., drag and lift) concatenated or applied as needed by the user.
	"""

	def __init__(self, latent_dim: int = 128, out_dim: int = 1):
		super().__init__()
		self.latent_dim = latent_dim
		# TODO: Replace the following with useful layers
		self.net = nn.Sequential(
			# Example placeholder: maps latent_dim -> out_dim
			nn.Linear(latent_dim, 256),
			nn.ReLU(inplace=True),
			nn.Linear(256, out_dim),
		)

	def forward(self, z: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
		# If conditioning is used, user can modify this method to incorporate cond
		if cond is not None:
			# Simple concatenation example; adapt to your architecture
			z = torch.cat([z, cond], dim=-1)
		return self.net(z)


class Discriminator(nn.Module):
	"""Discriminator skeleton. Replace or extend `self.net` with desired layers.

	forward(x, cond=None): x is sample. cond can be conditioning information.
	"""

	def __init__(self, in_dim: int = 1):
		super().__init__()
		# TODO: Replace the following with useful layers
		self.net = nn.Sequential(
			nn.Linear(in_dim, 256),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Linear(256, 1),
			nn.Sigmoid(),
		)

	def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
		# If conditioning is used, user can modify this method to incorporate cond
		if cond is not None:
			x = torch.cat([x, cond], dim=-1)
		return self.net(x)


def get_optimizers(
	generator: nn.Module,
	discriminator: nn.Module,
	aero: Optional[AeroCoefficients] = None,
	lr_g: float = 2e-4,
	lr_d: float = 2e-4,
	betas: Tuple[float, float] = (0.5, 0.999),
) -> Tuple[optim.Optimizer, optim.Optimizer, Optional[optim.Optimizer]]:
	"""Return Adam optimizers for generator, discriminator, and optionally aero coeffs.

	If aero contains learnable parameters they will be returned as a third optimizer.
	"""
	opt_g = optim.Adam(generator.parameters(), lr=lr_g, betas=betas)
	opt_d = optim.Adam(discriminator.parameters(), lr=lr_d, betas=betas)
	opt_a = None
	if aero is not None:
		# check if aero has parameters
		params = [p for p in aero.parameters()]
		if len(params) > 0:
			opt_a = optim.Adam(params, lr=lr_g, betas=betas)
	return opt_g, opt_d, opt_a


def write_training_script(path: str = "train_gan.py") -> None:
	"""Write a standalone training script template to `path`.

	The produced script expects a --model-path arg to point to this file so it can
	dynamically import the model definitions. This keeps training in a separate file.
	"""
	template = r"""#!/usr/bin/env python3
import argparse
import importlib.machinery
import importlib.util
import os
import torch


def load_model_module(model_path):
	loader = importlib.machinery.SourceFileLoader('gan_model', model_path)
	spec = importlib.util.spec_from_loader(loader.name, loader)
	module = importlib.util.module_from_spec(spec)
	loader.exec_module(module)
	return module


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--model-path', type=str, required=True, help='Path to the model file (this module)')
	parser.add_argument('--epochs', type=int, default=10)
	parser.add_argument('--batch-size', type=int, default=64)
	parser.add_argument('--lr', type=float, default=2e-4)
	args = parser.parse_args()

	mod = load_model_module(args.model_path)

	# Instantiate models - user can modify dimensions
	G = mod.Generator(latent_dim=128, out_dim=1)
	D = mod.Discriminator(in_dim=1)
	# Example: create learnable coefficients; set learnable=False to keep fixed
	aero = mod.AeroCoefficients(drag_init=0.1, lift_init=0.0, learnable=True)

	opt_g, opt_d, opt_a = mod.get_optimizers(G, D, aero, lr_g=args.lr, lr_d=args.lr)

	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	G.to(device); D.to(device); aero.to(device)

	# Minimal dummy training loop skeleton
	for epoch in range(args.epochs):
		# Replace with real dataloader
		# Example: random real data and random latent
		real = torch.randn(args.batch_size, 1, device=device)
		z = torch.randn(args.batch_size, 128, device=device)

		drag, lift = aero()
		cond = torch.stack([drag.expand(args.batch_size), lift.expand(args.batch_size)], dim=-1)

		# Generator step
		opt_g.zero_grad()
		fake = G(z, cond)
		pred_fake = D(fake, cond)
		loss_g = -torch.mean(torch.log(pred_fake + 1e-8))
		loss_g.backward()
		opt_g.step()

		# Discriminator step
		opt_d.zero_grad()
		pred_real = D(real, cond)
		pred_fake = D(fake.detach(), cond)
		loss_d = -torch.mean(torch.log(pred_real + 1e-8) + torch.log(1 - pred_fake + 1e-8))
		loss_d.backward()
		opt_d.step()

		# Aero coeffs step (if learnable)
		if opt_a is not None:
			opt_a.zero_grad()
			# If you have a loss term that depends on aero coefficients, compute and backprop
			# Placeholder: no-op, but keep optimizer.step() to update if grads exist
			opt_a.step()

		if epoch % 1 == 0:
			print(f"Epoch {epoch}: loss_g={loss_g.item():.4f} loss_d={loss_d.item():.4f}")


if __name__ == '__main__':
	main()
"""

	# write file
	with open(path, 'w') as f:
		f.write(template)


if __name__ == '__main__':
	# by default, emit train_gan.py next to this file for convenience
	out = os.path.join(os.path.dirname(__file__) if '__file__' in globals() else os.getcwd(), 'train_gan.py')
	write_training_script(out)
	print(f"Wrote training script to: {out}")

