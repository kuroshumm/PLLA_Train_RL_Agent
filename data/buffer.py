import torch
import numpy as np
from typing import List, Dict
from collections import defaultdict

from data.transition_data import TransitionData

class Buffer:
    """
    経験（TransitionData）を蓄積し、学習用のTensorバッチを提供する責務を持つクラス。
    """
    
    def __init__(self, capacity: int):
        self.capacity: int = capacity
        self.count: int = 0

        self.state: List[np.ndarray] = []
        self.reward: List[float] = []
        self.done: List[bool] = []
        self.next_state: List[np.ndarray] = []
        self.value: List[float] = []
        self.log_prob: List[float] = []
        self.raw_continuous_action: List[np.ndarray] = []
        self.discrete_action: List[np.ndarray] = []
        self.model_id: List[str] = []

    def store(self, transition_data: TransitionData):
        
        """遷移データ(Trajectory)を1つ保存する"""
        if self.count >= self.capacity:
            self.remove_old_data()  # 古いものから削除

        self.state.append(transition_data.states)
        self.reward.append(transition_data.rewards)
        self.done.append(transition_data.dones)
        self.next_state.append(transition_data.next_states)
        self.value.append(transition_data.values)
        self.log_prob.append(transition_data.log_probs)
        self.raw_continuous_action.append(transition_data.raw_continuous_actions)
        self.discrete_action.append(transition_data.discrete_actions)
        self.model_id.append(transition_data.model_id)

        self.count = len(self.state)

    def remove_old_data(self):
        self.state.pop(0)
        self.reward.pop(0)
        self.done.pop(0)
        self.next_state.pop(0)
        self.value.pop(0)
        self.log_prob.pop(0)
        self.raw_continuous_action.pop(0)
        self.discrete_action.pop(0)
        self.model_id.pop(0)

    def get_grouped_tensor_data(self) -> Dict[str, TransitionData]:
        """
        蓄積された全Trajectoryをmodel_idごとにグループ化し、
        それぞれをTensorに変換した辞書を返す。
        """
        if not self.state:
            return {}

        # model_idごとにデータをグループ化
        grouped_data = defaultdict(lambda: {
            'states': [], 'rewards': [], 'dones': [], 'next_states': [],
            'values': [], 'log_probs': [], 'raw_continuous_actions': [], 'discrete_actions': []
        })

        for i in range(self.count):
            m_id = self.model_id[i]
            grouped_data[m_id]['states'].append(self.state[i])
            grouped_data[m_id]['rewards'].append(self.reward[i])
            grouped_data[m_id]['dones'].append(self.done[i])
            grouped_data[m_id]['next_states'].append(self.next_state[i])
            grouped_data[m_id]['values'].append(self.value[i])
            grouped_data[m_id]['log_probs'].append(self.log_prob[i])
            grouped_data[m_id]['raw_continuous_actions'].append(self.raw_continuous_action[i])
            grouped_data[m_id]['discrete_actions'].append(self.discrete_action[i])

        # 各グループをTensorに変換
        tensor_dict: Dict[str, TransitionData] = {}
        for m_id, data in grouped_data.items():
            states = torch.tensor(np.array(data['states']), dtype=torch.float32)
            rewards = torch.tensor(np.array(data['rewards']), dtype=torch.float32)
            dones = torch.tensor(np.array(data['dones']), dtype=torch.float32)
            next_states = torch.tensor(np.array(data['next_states']), dtype=torch.float32)
            old_log_probs = torch.tensor(np.array(data['log_probs']), dtype=torch.float32)
            values = torch.tensor(np.array(data['values']), dtype=torch.float32)

            # 連続値アクション
            if data['raw_continuous_actions'] and data['raw_continuous_actions'][0] is not None:
                continuous_actions_np = np.vstack(data['raw_continuous_actions'])
            else:
                continuous_actions_np = np.empty((len(data['states']), 0), dtype=np.float32)
            raw_continuous_actions = torch.tensor(continuous_actions_np, dtype=torch.float32)

            # 離散アクション
            if data['discrete_actions'] and data['discrete_actions'][0] is not None:
                discrete_actions_np = np.vstack(data['discrete_actions'])
            else:
                discrete_actions_np = np.empty((len(data['states']), 0), dtype=np.int64)
            discrete_actions = torch.tensor(discrete_actions_np, dtype=torch.int64)

            tensor_dict[m_id] = TransitionData(
                states=states,
                rewards=rewards,
                dones=dones,
                next_states=next_states,
                values=values,
                log_probs=old_log_probs,
                raw_continuous_actions=raw_continuous_actions,
                discrete_actions=discrete_actions,
                model_id=m_id
            )
            
        return tensor_dict

    def clear(self):
        """バッファを空にする"""
        self.state.clear()
        self.reward.clear()
        self.done.clear()
        self.next_state.clear()
        self.value.clear()
        self.log_prob.clear()
        self.raw_continuous_action.clear()
        self.discrete_action.clear()
        self.model_id.clear()
        self.count = 0

    def is_ready(self, min_size: int) -> bool:
        """学習に十分なデータが蓄積されているかチェック"""
        return self.count >= min_size

    def __len__(self) -> int:
        return self.count