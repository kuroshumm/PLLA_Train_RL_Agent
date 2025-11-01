import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.base_env import ActionTuple

from common.running_mean_std import RunningMeanStd
from enviroment.custom_side_channel import AgentStateSideChannel

import pdb

# 我々の設計/実装物をインポート
from settings.setting import EnvironmentSettings

class UnityEnvWrapper:
    """
    Unity ML-Agents環境のラッパークラス。
    """
    def __init__(self, env_settings: EnvironmentSettings):
        """
        設定オブジェクトに基づき、Unity環境を初期化して接続を確立します。

        Args:
            env_settings (EnvironmentSettings): YAMLから読み込まれた環境設定。
        """
        print("Initializing Unity Environment...")
        self.engine_channel = EngineConfigurationChannel()
        self.agent_state_channel = AgentStateSideChannel()

        # PydanticのSettingsオブジェクトから値を取得
        self.env = UnityEnvironment(
            file_name=env_settings.env_path,
            seed=env_settings.seed,
            side_channels=[self.engine_channel, self.agent_state_channel]
        )
        self.engine_channel.set_configuration_parameters(time_scale=env_settings.time_scale)
        print("✓ Unity Environment initialized.")

        self.env.reset()
        self.behavior_name = list(self.env.behavior_specs.keys())[0]
        self.behavior_spec = self.env.behavior_specs[self.behavior_name]
        
        print(f"Behavior Name: {self.behavior_name}")

        self.should_normalize = env_settings.normalize_observations
        state_size = self.get_state_size()
        
        # 正規化が有効な場合、RunningMeanStdのインスタンスを作成
        if self.should_normalize:
            self.obs_rms = RunningMeanStd(shape=(state_size,))
            print(f"Observation normalization is ENABLED. State size: {state_size}")
        else:
            print("Observation normalization is DISABLED.")

    def get_state_size(self) -> int:
        """状態空間のサイズを取得します。"""
        return self.behavior_spec.observation_specs[0].shape[0]

    def get_continuous_action_size(self) -> int:
        """連続値アクション空間のサイズを取得します。"""
        return self.behavior_spec.action_spec.continuous_size

    def get_discrete_action_size(self) -> int:
        """離散値アクション空間のサイズ（分岐数）を取得します。"""
        # 離散値アクションがない場合は0を返す
        if self.behavior_spec.action_spec.discrete_size > 0:
            return self.behavior_spec.action_spec.discrete_branches[0]
        return 0

    def reset(self) -> np.ndarray:
        """環境をリセットし、最初の状態を返します。"""
        self.env.reset()
        decision_steps, _ = self.env.get_steps(self.behavior_name)
        state = decision_steps.obs[0][0]

        if self.should_normalize:
            # 統計情報を更新し、正規化された状態を返す
            self.obs_rms.update(state)
            return self.obs_rms.normalize(state)

        return state

    def step(self, continuous_action: np.ndarray, discrete_action: np.ndarray) -> tuple[np.ndarray, float, bool]:
        """
        行動を環境に送信し、(次の状態, 報酬, 完了フラグ) を返します。
        """
        # 我々のActionInfo形式からML-AgentsのActionTuple形式に変換
        action_tuple = ActionTuple(continuous=continuous_action, discrete=discrete_action)

        self.env.set_actions(self.behavior_name, action_tuple)
        self.env.step()
        decision_steps, terminal_steps = self.env.get_steps(self.behavior_name)

        done = len(terminal_steps) > 0
        if done:
            next_state = terminal_steps.obs[0][0]
            reward = terminal_steps.reward[0]
        else:
            next_state = decision_steps.obs[0][0]
            reward = decision_steps.reward[0]
            
        if self.should_normalize:
            # 統計情報を更新し、正規化された次の状態を返す
            self.obs_rms.update(next_state)
            next_state = self.obs_rms.normalize(next_state)
        
        return next_state, reward, done

    def close(self):
        """環境をクローズします。"""
        self.env.close()
        print("Unity Environment closed.")