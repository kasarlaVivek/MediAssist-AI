from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    app_name: str = "MediAssist AI"
    app_env: str = "development"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    frontend_origin: str = "http://localhost:5173"
    # Local operator configuration only. No token means protected API disabled.
    profiles_dir: Path | None = None
    demo_samples_dir: Path | None = None
    phase6_api_token: SecretStr | None = None

    @property
    def operator_token_configured(self) -> bool:
        token = self.phase6_api_token.get_secret_value() if self.phase6_api_token else ""
        return len(token) >= 32 and token.isascii() and token.strip() == token

    phase6_checkpoint: str = "artifacts/models/phase2/run-01/best.pt"
    phase6_storage_dir: str = "storage/results/phase6"

    # Phase 8.5: server-owned, frozen research artifacts; no request-supplied paths.
    phase85_checkpoint: str = "artifacts/models/phase8_1/run-01/best.pt"
    phase85_manifest: str = "data/manifests/brain-mri-v1/manifest.json"
    phase85_evaluation: str = "artifacts/reports/phase8_1/evaluation/evaluation.json"
    phase85_hybrid_dir: str = "artifacts/reports/phase8_2_2"
    phase85_storage_dir: str = "storage/results/phase85"

    # Phase 9.5: operator-installed, evaluated brain slice classifier bundle.
    phase95_bundle_dir: str = "artifacts/models/phase9_5/bundle"
    phase95_storage_dir: str = "storage/results/phase95"

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()
