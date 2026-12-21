"""Turning an accepted draft into a report: evidence, explanations, figures, provenance, rendering."""
from __future__ import annotations

import hashlib
from typing import Mapping

from ....domain.ids import RENDERING, new_id
from ....domain.report import (
    ReportArtifact,
    ReportRendering,
)
from ....persistence.object_store import ObjectNotFound, ObjectRef
from ....report.figures import (
    FigureRejected,
    sanitize_svg,
)
from ....report.renderers import (
    RendererUnavailable,
)
from ._common import RENDERERS, _now


class ReportAssemblyMixin:
    """Assembly of the accepted report artifact."""


    async def _figure_svgs(
        self, uow, artifact: ReportArtifact, *, owner_id: str, session_id: str
    ) -> dict[str, str]:
        """``figure_id -> sanitized SVG source`` for every figure the report shows.

        Re-sanitized on the way out even though the stored bytes were sanitized
        on the way in. The stored bytes are what a renderer inlines into HTML a
        reader opens, and "it was clean when we wrote it" is not a property this
        function can verify about a blob it just fetched — the hash check proves
        the bytes are the ones recorded, not that the recording was safe.

        A figure that cannot be resolved is simply absent from the map, and the
        renderers fall back to its alt text: the report still says what the
        picture would have said.
        """
        if self._objects is None:
            return {}
        resolved: dict[str, str] = {}
        for figure in artifact.figures:
            if figure.media_type != "image/svg+xml":
                continue
            attachment = await uow.attachments.get(figure.attachment_id, owner_id=owner_id)
            if attachment is None or attachment.session_id != session_id:
                continue
            try:
                data = await self._objects.get(ObjectRef(attachment.object_uri))
            except ObjectNotFound:
                continue
            if hashlib.sha256(data).hexdigest() != figure.content_sha256:
                continue
            try:
                resolved[figure.figure_id] = sanitize_svg(data.decode("utf-8"))
            except (FigureRejected, UnicodeDecodeError):
                continue
        return resolved

    async def _render(
        self, artifact: ReportArtifact, build, figure_svgs: Mapping[str, str] | None = None
    ) -> tuple[tuple[ReportRendering, ...], list[dict[str, str]]]:
        """Produce every requested format this deployment can produce.

        A format that fails is recorded as a failure and the report still
        exists: the artifact is the report, and losing a PDF must not lose the
        document (eval scenario 14).
        """
        renderings: list[ReportRendering] = []
        failures: list[dict[str, str]] = []
        for fmt in build.request.output_formats:
            entry = RENDERERS.get(fmt)
            if entry is None:
                failures.append(
                    {
                        "format": fmt,
                        "reason": f"no renderer is pinned for {fmt!r} in this deployment",
                    }
                )
                continue
            media_type, version, renderer = entry
            try:
                rendered = renderer(artifact, figure_svgs=figure_svgs or {})
            except RendererUnavailable as exc:
                failures.append({"format": fmt, "reason": str(exc)})
                continue
            data = rendered if isinstance(rendered, bytes) else rendered.encode("utf-8")
            digest = hashlib.sha256(data).hexdigest()
            key = f"reports/{artifact.id}/{fmt}-{digest[:16]}"
            if self._objects is None:
                failures.append(
                    {
                        "format": fmt,
                        "reason": "this deployment has no object store, so no file was written",
                    }
                )
                continue
            await self._objects.put(key, data, content_type=media_type)
            renderings.append(
                ReportRendering(
                    rendering_id=new_id(RENDERING),
                    format=fmt,
                    media_type=media_type,
                    object_uri=key,
                    content_sha256=digest,
                    size_bytes=len(data),
                    renderer_version=version,
                    created_at=_now(),
                )
            )
        return tuple(renderings), failures
