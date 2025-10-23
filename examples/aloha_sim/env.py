import gym_aloha  # noqa: F401
import gymnasium
import numpy as np
from openpi_client import image_tools
from openpi_client.runtime import environment as _environment
from typing_extensions import override


class AlohaSimEnvironment(_environment.Environment):
    """An environment for an Aloha robot in simulation."""

    def __init__(self, task: str, obs_type: str = "pixels_agent_pos", seed: int = 0, max_episode_steps: int | None = None,) -> None:
        np.random.seed(seed)
        self._rng = np.random.default_rng(seed)


        make_kwargs = dict(obs_type=obs_type)
        if max_episode_steps is not None and max_episode_steps > 0:
            # Gymnasium은 make()에 전달된 max_episode_steps로 EnvSpec의 기본값을 오버라이드합니다.
            # TimeLimit 래퍼의 스텝 한도를 바꿔 더 길게 굴릴 수 있어요.
            make_kwargs["max_episode_steps"] = max_episode_steps
        self._gym = gymnasium.make(task, **make_kwargs)

        # self._gym = gymnasium.make(task, obs_type=obs_type)

        self._last_obs = None
        self._done = True
        self._episode_reward = 0.0

        self._step_count = 0

        print(">>> gym.spec.max_episode_steps =", getattr(self._gym.spec, "max_episode_steps", None))


    @override
    def reset(self) -> None:
        gym_obs, _ = self._gym.reset(seed=int(self._rng.integers(2**32 - 1)))
        self._last_obs = self._convert_observation(gym_obs)  # type: ignore
        self._done = False
        self._episode_reward = 0.0

    @override
    def is_episode_complete(self) -> bool:
        return self._done

    @override
    def get_observation(self) -> dict:
        if self._last_obs is None:
            raise RuntimeError("Observation is not set. Call reset() first.")

        return self._last_obs  # type: ignore

    @override
    def apply_action(self, action: dict) -> None:
        gym_obs, reward, terminated, truncated, info = self._gym.step(action["actions"])
        self._last_obs = self._convert_observation(gym_obs)  # type: ignore
        self._step_count = getattr(self, "_step_count", 0) + 1
        if terminated or truncated:
            print(f">>> done at step={self._step_count}, terminated={terminated}, truncated={truncated}")


        self._done = terminated or truncated
        self._episode_reward = max(self._episode_reward, reward)

    def _convert_observation(self, gym_obs: dict) -> dict:
        img = gym_obs["pixels"]["top"]
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))
        # Convert axis order from [H, W, C] --> [C, H, W]
        img = np.transpose(img, (2, 0, 1))

        return {
            "state": gym_obs["agent_pos"],
            "images": {"cam_high": img},
        }
