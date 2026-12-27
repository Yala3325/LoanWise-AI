/**
 * Export a rendered Recharts / SVG chart container into a high-resolution PNG data URL
 * while preserving the exact rendered aspect ratio. Returns null gracefully if unavailable.
 */
export async function exportChartToPng(
  containerElement,
  { scale = 1.5, backgroundColor = '#FFFFFF', format = 'image/jpeg', quality = 0.88 } = {}
) {
  if (
    typeof window === 'undefined' ||
    typeof document === 'undefined' ||
    !containerElement
  ) {
    return null;
  }

  try {
    const svgEl =
      containerElement.querySelector('svg.recharts-surface') ||
      containerElement.querySelector('svg');
    if (!svgEl) return null;

    const rect = svgEl.getBoundingClientRect();
    const width = Math.max(
      1,
      Math.round(rect.width || Number(svgEl.getAttribute('width')) || 640)
    );
    const height = Math.max(
      1,
      Math.round(rect.height || Number(svgEl.getAttribute('height')) || 320)
    );

    const cloned = svgEl.cloneNode(true);
    cloned.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    cloned.setAttribute('xmlns:xlink', 'http://www.w3.org/1999/xlink');
    cloned.setAttribute('width', String(width));
    cloned.setAttribute('height', String(height));
    if (!cloned.getAttribute('viewBox')) {
      cloned.setAttribute('viewBox', `0 0 ${width} ${height}`);
    }

    // Ensure crisp white background inside exported SVG
    const bgRect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    bgRect.setAttribute('x', '0');
    bgRect.setAttribute('y', '0');
    bgRect.setAttribute('width', String(width));
    bgRect.setAttribute('height', String(height));
    bgRect.setAttribute('fill', backgroundColor);
    cloned.insertBefore(bgRect, cloned.firstChild);

    const serializer = new XMLSerializer();
    const svgString = serializer.serializeToString(cloned);
    const svgDataUrl = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(
      svgString
    )}`;

    const img = await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = (err) => reject(err);
      image.src = svgDataUrl;
    });

    const canvas = document.createElement('canvas');
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    ctx.fillStyle = backgroundColor;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    return {
      dataUrl: canvas.toDataURL(format, quality),
      width,
      height,
      aspectRatio: width / height,
      format,
    };
  } catch {
    return null;
  }
}
