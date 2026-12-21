"""Latest versions of SDKs and frameworks from PyPI and npm (no key)."""
from __future__ import annotations

from datetime import datetime

from ..http import fetch
from ..models import NewsItem


async def latest_version(package: str, registry: str = "pypi") -> NewsItem:
    if registry == "npm":
        data = await fetch(f"https://registry.npmjs.org/{package}", ttl=1800)
        version = data.get("dist-tags", {}).get("latest", "?")
        released = data.get("time", {}).get(version)
        return NewsItem(
            source="npm",
            title=f"{package} {version}",
            url=f"https://www.npmjs.com/package/{package}",
            summary=data.get("description") or "",
            published_at=datetime.fromisoformat(released.replace("Z", "+00:00")) if released else None,
        )

    data = await fetch(f"https://pypi.org/pypi/{package}/json", ttl=1800)
    info = data.get("info", {})
    version = info.get("version", "?")
    files = data.get("releases", {}).get(version) or data.get("urls") or []
    released = files[0].get("upload_time_iso_8601") if files else None
    return NewsItem(
        source="pypi",
        title=f"{package} {version}",
        url=info.get("release_url") or f"https://pypi.org/project/{package}/",
        summary=info.get("summary") or "",
        published_at=datetime.fromisoformat(released.replace("Z", "+00:00")) if released else None,
    )
