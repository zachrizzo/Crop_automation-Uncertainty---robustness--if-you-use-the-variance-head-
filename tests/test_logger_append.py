import os
import tempfile
from greenhouse_sim.core.logging import ParquetLogger, LoggerConfig


def test_logger_appends():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "log.parquet")
        logger = ParquetLogger(LoggerConfig(out_path=path, sim_version="0.1.0"))
        logger.start_episode({})
        for i in range(3):
            logger.log_step(
                step=i,
                crop="cannabis",
                room_id="roomA",
                timestamp=float(i),
                state_true={"temp": 20.0},
                state_meas={"temp": 20.0},
                action={"a": 1.0},
                costs={"c": 1.0},
                features={"f": 1.0},
                rewards={"r": 1.0},
                constraints={"violated": False, "which": []},
            )
        logger.close_episode()
        # Append again
        logger.start_episode({})
        logger.log_step(
            step=0,
            crop="cannabis",
            room_id="roomA",
            timestamp=0.0,
            state_true={"temp": 20.0},
            state_meas={"temp": 20.0},
            action={"a": 1.0},
            costs={"c": 1.0},
            features={"f": 1.0},
            rewards={"r": 1.0},
            constraints={"violated": False, "which": []},
        )
        logger.close_episode()
        assert os.path.exists(path)


