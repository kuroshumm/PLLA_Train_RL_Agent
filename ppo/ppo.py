import pdb
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import LinearLR
from torch.utils.data import DataLoader
import numpy as np
from typing import List, Dict

from data.action_info import ActionInfo
from data.buffer import Buffer
from base.learning_algorithm_base import LearningAlgorithmBase
from settings.setting import AlgorithmSettings, TrainerSettings
from common.reward_normalizer import RewardNormalizer
from common.checkpoint_manager import CheckpointData
from .gae_calculator import GAECalculator
from .ppo_loss_calculator import PPOLossCalculator
from .model.ppo_network import PPONetwork
from data.transition_data import TrainData, TrainDataset

class PPOAlgorithm(LearningAlgorithmBase):
    def __init__(self, state_size: int, algorithm_settings_list: List[AlgorithmSettings], trainer_settings: TrainerSettings):
        
        self.settings_list = algorithm_settings_list
        self.networks: Dict[str, PPONetwork] = {}
        self.optimizers: Dict[str, optim.Adam] = {}
        self.schedulers: Dict[str, LinearLR] = {}
        self.loss_calculators: Dict[str, PPOLossCalculator] = {}
        self.gae_calculators: Dict[str, GAECalculator] = {}

        for settings in self.settings_list:
            model_id = settings.model_id
            hp = settings.hyperparameters
            ppo_hp = hp.ppo
            action_space = settings.action_space

            continuous_action_size = action_space.continuous_action.get("size", 0) if action_space.use_continuous else 0
            discrete_action_size = action_space.discrete_action.get("size", 0) if action_space.use_discrete else 0

            network = PPONetwork(
                state_size,
                continuous_action_size,
                discrete_action_size,
                settings.model.hidden_size
            )
            optimizer = optim.Adam(network.parameters(), lr=hp.learning_rate)
            scheduler = LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=hp.learning_rate_end / hp.learning_rate,
                total_iters=trainer_settings.max_steps
            )
            loss_calculator = PPOLossCalculator(
                clip_epsilon=ppo_hp.clip_epsilon,
                value_coef=ppo_hp.value_coef,
                entropy_coef=ppo_hp.entropy_coef
            )
            gae_calculator = GAECalculator(gamma=hp.gamma, gae_lambda=ppo_hp.gae_lambda)

            self.networks[model_id] = network
            self.optimizers[model_id] = optimizer
            self.schedulers[model_id] = scheduler
            self.loss_calculators[model_id] = loss_calculator
            self.gae_calculators[model_id] = gae_calculator

        self.reward_normalizer = RewardNormalizer()
        print(f"PPOAlgorithm initialized with {len(self.networks)} models.")

    def decide_action(self, state: np.ndarray, model_id: str) -> ActionInfo:
        network = self.networks[model_id]
        network.eval()

        with torch.no_grad():
            state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            
            continuous_dist, discrete_dist = network.get_action_distribution(state_tensor)
            value = network.get_value(state_tensor).item()
            
            log_probs = []
            continuous_action_clipped = None
            raw_continuous_action = None
            discrete_action_np = None

            if continuous_dist is not None:
                continuous_action_sample = continuous_dist.sample()
                raw_continuous_action = continuous_action_sample.cpu().numpy().flatten()
                log_probs.append(continuous_dist.log_prob(continuous_action_sample).sum(axis=-1))
                continuous_action_clipped = torch.clip(continuous_action_sample, -1.0, 1.0).cpu().numpy()
            
            if discrete_dist is not None:
                discrete_action = discrete_dist.sample()
                discrete_action_np = discrete_action.cpu().numpy()
                log_probs.append(discrete_dist.log_prob(discrete_action))

            log_prob = torch.stack(log_probs, dim=-1).sum(dim=-1).item()

        return ActionInfo(
            continuous_action=continuous_action_clipped,
            discrete_action=discrete_action_np,
            raw_continuous_action=raw_continuous_action,
            value=value,
            log_prob=log_prob,
        )

    def train(self, buffer: Buffer) -> Dict[str, float]:
        grouped_tensors = buffer.get_grouped_tensor_data()
        if not grouped_tensors:
            return {}

        total_loss_dict = {}

        for model_id, batch_tensors in grouped_tensors.items():
            network = self.networks[model_id]
            optimizer = self.optimizers[model_id]
            scheduler = self.schedulers[model_id]
            loss_calculator = self.loss_calculators[model_id]
            gae_calculator = self.gae_calculators[model_id]
            settings = next(s for s in self.settings_list if s.model_id == model_id)

            network.train()
            
            states = batch_tensors.states
            values = batch_tensors.values
            rewards = batch_tensors.rewards
            dones = batch_tensors.dones
            next_states = batch_tensors.next_states
            old_log_probs = batch_tensors.log_probs
            raw_continuous_actions = batch_tensors.raw_continuous_actions
            discrete_actions = batch_tensors.discrete_actions

            normalized_rewards = rewards

            with torch.no_grad():
                next_values = network.get_value(next_states).squeeze()

            advantages = gae_calculator.calculate(
                normalized_rewards, values, next_values, dones
            )
            returns = advantages + values

            dataset = TrainDataset(
                TrainData(
                    states=states,
                    old_log_probs=old_log_probs,
                    advantages=advantages,
                    returns=returns,
                    values=values,
                    continuous_actions=raw_continuous_actions,
                    discrete_actions=discrete_actions,
                )
            )
            dataloader = DataLoader(dataset, batch_size=settings.hyperparameters.batch_size, shuffle=True)

            loss_list = []
            epochs = settings.hyperparameters.ppo.epochs
            for _ in range(epochs):
                for batch in dataloader:
                    advantages_norm = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)
                    batch_data = batch._replace(advantages=advantages_norm)

                    loss = loss_calculator.compute(network, batch_data)
                    loss_list.append(loss.item())
                    
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(network.parameters(), settings.hyperparameters.ppo.max_grad_norm)
                    optimizer.step()
            
            if scheduler is not None:
                scheduler.step()

            if loss_list:
                total_loss_dict[f"model_{model_id}_loss"] = sum(loss_list) / len(loss_list)

        return total_loss_dict
    
    def get_checkpoint_state(self) -> CheckpointData:
        network_state_dicts = {mid: net.state_dict() for mid, net in self.networks.items()}
        optimizer_state_dicts = {mid: opt.state_dict() for mid, opt in self.optimizers.items()}
        scheduler_state_dicts = {mid: sch.state_dict() for mid, sch in self.schedulers.items()}
        
        return CheckpointData(
            network_state_dicts=network_state_dicts,
            optimizer_state_dicts=optimizer_state_dicts,
            scheduler_state_dicts=scheduler_state_dicts
        )

    def load_from_checkpoint(self, checkpoint_data: CheckpointData):
        network_state_dicts = checkpoint_data.get('network_state_dicts', {})
        optimizer_state_dicts = checkpoint_data.get('optimizer_state_dicts', {})
        scheduler_state_dicts = checkpoint_data.get('scheduler_state_dicts', {})

        for model_id, network in self.networks.items():
            if model_id in network_state_dicts:
                network.load_state_dict(network_state_dicts[model_id])
        
        for model_id, optimizer in self.optimizers.items():
            if model_id in optimizer_state_dicts:
                optimizer.load_state_dict(optimizer_state_dicts[model_id])

        for model_id, scheduler in self.schedulers.items():
            if model_id in scheduler_state_dicts:
                scheduler.load_state_dict(scheduler_state_dicts[model_id])

        print("✓ PPOAlgorithm state has been loaded from checkpoint for all models.")