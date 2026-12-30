import json
import os
from datetime import datetime
from typing import Dict, Optional, List
import logging

logger = logging.getLogger(__name__)


class StateManager:
    """
    状态管理器，支持保存最近三次状态和运行参数
    """
    MAX_HISTORY = 3

    def __init__(self, state_dir: str = "data/output/state"):
        self.state_dir = state_dir
        os.makedirs(state_dir, exist_ok=True)

    def _state_file(self, stage: str) -> str:
        return os.path.join(self.state_dir, f"{stage}_state.json")

    def _pipeline_state_file(self) -> str:
        return os.path.join(self.state_dir, "pipeline_state.json")

    def save_pipeline_state(self, stages: List[str], dataset_name: str = None, completed_stages: List[str] = None):
        """
        保存管道运行状态，包括所有任务、已完成任务和数据集名称
        """
        path = self._pipeline_state_file()
        
        history = []
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    history = data.get('history', [])
            except Exception:
                history = []

        new_entry = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'all_stages': stages,
            'completed_stages': completed_stages or [],
            'dataset_name': dataset_name,
        }
        
        history.insert(0, new_entry)
        history = history[:self.MAX_HISTORY]

        data = {
            'current': new_entry,
            'history': history,
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Pipeline state saved: all_stages={stages}, completed={completed_stages or []}, dataset={dataset_name}")

    def update_completed_stages(self, completed_stages: List[str]):
        """
        更新已完成的任务列表
        """
        path = self._pipeline_state_file()
        if not os.path.exists(path):
            return
        
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if 'current' in data:
                data['current']['completed_stages'] = completed_stages
                data['current']['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
                if 'history' in data and len(data['history']) > 0:
                    data['history'][0] = data['current']
                
                with open(path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                logger.info(f"Updated completed stages: {completed_stages}")
        except Exception as e:
            logger.error(f"Failed to update completed stages: {e}")

    def load_pipeline_state(self) -> Optional[Dict]:
        """
        加载最近的管道运行状态
        """
        path = self._pipeline_state_file()
        if not os.path.exists(path):
            return None
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get('current') or data.get('history', [None])[0]
        except Exception as e:
            logger.error(f"Failed to load pipeline state: {e}")
            return None

    def get_pending_stages(self) -> List[str]:
        """
        获取待执行的任务列表
        """
        state = self.load_pipeline_state()
        if not state:
            return []
        
        all_stages = state.get('all_stages', [])
        completed_stages = state.get('completed_stages', [])
        
        pending = [s for s in all_stages if s not in completed_stages]
        return pending

    def get_history(self) -> List[Dict]:
        """
        获取历史状态记录
        """
        path = self._pipeline_state_file()
        if not os.path.exists(path):
            return []
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get('history', [])
        except Exception:
            return []

    def save_state(self, stage: str, state: Dict):
        """
        保存阶段状态
        """
        path = self._state_file(stage)
        state['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        logger.info(f"State saved for stage '{stage}'")

    def load_state(self, stage: str) -> Optional[Dict]:
        """
        加载阶段状态
        """
        path = self._state_file(stage)
        if not os.path.exists(path):
            return None
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load state for '{stage}': {e}")
            return None

    def clear_state(self, stage: str = None):
        """
        清除状态文件
        """
        if stage:
            path = self._state_file(stage)
            if os.path.exists(path):
                os.remove(path)
        else:
            for f in os.listdir(self.state_dir):
                if f.endswith('_state.json'):
                    os.remove(os.path.join(self.state_dir, f))

    def clear_pipeline_state(self):
        """
        清除管道状态
        """
        path = self._pipeline_state_file()
        if os.path.exists(path):
            os.remove(path)

    def has_state(self, stage: str) -> bool:
        """
        检查是否存在阶段状态
        """
        return os.path.exists(self._state_file(stage))

    def has_pipeline_state(self) -> bool:
        """
        检查是否存在管道状态
        """
        return os.path.exists(self._pipeline_state_file())
