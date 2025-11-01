import uuid
from mlagents_envs.side_channel.side_channel import (
    SideChannel,
    IncomingMessage,
    OutgoingMessage
)

import pdb

class AgentStateSideChannel(SideChannel):
    """
    Python から Unity へ文字列を送信し、
    Unity からの文字列をコンソールに出力するカスタム SideChannel
    """

    def __init__(self) -> None:
        # 固有のUUIDを定義 (このIDを Unity 側でも使用する)
        channel_id = uuid.UUID("621f0a70-4f87-11ea-a6bf-784f4387d1f7")
        super().__init__(channel_id)

        self.last_received_state : str = ""

    # 1. Unity からメッセージを受信したときに呼ばれるメソッド
    def on_message_received(self, msg: IncomingMessage) -> None:
        """Unity からのメッセージを処理する"""
        # read_string() で文字列をデコード
        message = msg.read_string()
        print(f"[Unity -> Python]: {message}")

        # messageが空の場合は無視
        if not message:
            return

        # string型の状態IDを保存
        self.last_received_state = message

    def get_and_clear_last_command(self) -> str:
        """
        最新のコマンドを取得し、取得後はクリアする
        (同じコマンドを何度も処理しないようにするため)
        """
        command = self.last_received_state
        self.last_received_state = "" # 取得したらクリア
        return command

    # 2. Unity へメッセージを送信するためのヘルパーメソッド (独自に実装)
    def send_string_to_unity(self, message: str) -> None:
        """Unity へ文字列メッセージを送信する"""
        # OutgoingMessage を作成
        msg = OutgoingMessage()
        # write_string() で文字列をエンコード
        msg.write_string(message)
        
        # データを送信キューに追加 (実際の送信は env.step() 時に行われる)
        super().queue_message_to_send(msg)