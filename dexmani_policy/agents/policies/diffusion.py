from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.common.config import validate_ddim_steps


class DiffusionPolicy(Policy):
    @staticmethod
    def validate_inference_steps(steps: int, agent_config: dict) -> int:
        return validate_ddim_steps(
            steps, "inference_steps", num_training_steps=agent_config["num_training_steps"],
        )
