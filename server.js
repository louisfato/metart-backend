/**
 * Image edit API for Android client (multipart): tool, image, optional prompt.
 * Uses OpenAI Images Edit API; returns { success, imageUrl }.
 */
const path = require('path');
require('dotenv').config({ path: path.join(__dirname, '.env') });

const express = require('express');
const fs = require('fs');
const crypto = require('crypto');
const multer = require('multer');
const sharp = require('sharp');
const OpenAI = require('openai');
const { toFile } = require('openai');

const PORT = Number(process.env.PORT) || 3000;
const UPLOAD_DIR = path.join(__dirname, 'uploads', 'tmp');
const EDITED_DIR = path.join(__dirname, 'edited-cache');

const VALID_TOOLS = new Set([
  'blur',
  'remove_bg',
  'hair_color',
  'enhance',
  'beauty_retouch',
  'makeup',
  'impression',
  'remove_object',
]);

function ensureDirs() {
  [UPLOAD_DIR, EDITED_DIR].forEach((d) => {
    if (!fs.existsSync(d)) fs.mkdirSync(d, { recursive: true });
  });
}

function getPublicBaseUrl(req) {
  const fromEnv = (process.env.PUBLIC_BASE_URL || '').trim().replace(/\/$/, '');
  if (fromEnv) return fromEnv;
  const host = req.get('host') || `127.0.0.1:${PORT}`;
  let proto = req.protocol || 'http';
  if (host.includes('10.0.2.2') || host.includes('192.168.') || host.includes('172.')) {
    proto = 'http';
  }
  return `${proto}://${host}`;
}

/**
 * Map tool + optional client prompt → edit instruction for OpenAI.
 */
function buildEditPrompt(tool, bodyPrompt) {
  const extra = (bodyPrompt || '').trim();

  switch (tool) {
    case 'blur':
      return (
        'Apply a natural photographic blur to this image (shallow depth-of-field look). ' +
        'Keep framing and composition identical; soften detail smoothly without cropping.' +
        (extra ? ` Additional hints: ${extra}` : '')
      );
    case 'remove_bg':
      return (
        'Remove the background entirely. Place the main subject on a fully transparent background ' +
        'with clean anti-aliased edges; preserve fine hair and transparency around edges.' +
        (extra ? ` Additional hints: ${extra}` : '')
      );
    case 'hair_color':
      return (
        'Edit this portrait: change hair color and finish in a photorealistic way. ' +
        'Keep the person’s face and identity unchanged. ' +
        (extra
          ? `Target look / color: ${extra}.`
          : 'Use a natural, salon-quality result.')
      );
    case 'enhance':
      return (
        'Enhance this image: improve sharpness, clarity, micro-contrast, and overall detail. ' +
        'Do not change composition or add new objects.' +
        (extra ? ` User quality hint: ${extra}` : '')
      );
    case 'beauty_retouch':
      return (
        'Professional beauty retouch for this portrait: natural skin smoothing, balanced tones, ' +
        'subtle blemish softening; keep skin texture realistic and identity unchanged.' +
        (extra ? ` User retouch parameters: ${extra}` : '')
      );
    case 'makeup':
      return (
        'Apply photorealistic makeup to this face: enhance eyes, lips, and subtle contour; ' +
        'match a tasteful look and preserve identity. ' +
        (extra ? `Target style: ${extra}.` : 'Keep it natural and camera-ready.')
      );
    case 'impression': {
      const style = extra || 'cinematic color grade with rich contrast and mood';
      return (
        'Apply a strong creative color grade and photographic style to this image: ' +
        `${style}. Preserve the original scene and subjects; change look and atmosphere only.`
      );
    }
    case 'remove_object':
      return (
        'Remove unwanted or distracting objects from this image and seamlessly inpaint the area ' +
        'so lighting and texture match the rest of the photo. Do not remove the main subject.' +
        (extra ? ` Hints: ${extra}` : '')
      );
    default:
      throw new Error(`Unknown tool: ${tool}`);
  }
}

/**
 * Normalize client upload to PNG 1024×1024 (DALL·E / image API friendly).
 */
async function preparePngForEdit(inputPath) {
  const outPath = path.join(UPLOAD_DIR, `prep-${crypto.randomUUID()}.png`);
  await sharp(inputPath)
    .rotate()
    .resize(1024, 1024, { fit: 'cover', position: 'attention' })
    .png({ compressionLevel: 6 })
    .toFile(outPath);
  return outPath;
}

function isGptImageModel(model) {
  return typeof model === 'string' && (model.startsWith('gpt-image') || model === 'chatgpt-image-latest');
}

/**
 * @param {import('openai').OpenAI} openai
 */
async function runImageEdit(openai, { prepPngPath, prompt, tool }) {
  const model = (process.env.OPENAI_IMAGE_MODEL || 'gpt-image-1').trim();
  const imageStream = fs.createReadStream(prepPngPath);
  const image = await toFile(imageStream, 'input.png', { type: 'image/png' });

  const params = {
    model,
    image,
    prompt,
    n: 1,
    size: '1024x1024',
  };

  if (tool === 'remove_bg' && isGptImageModel(model)) {
    params.background = 'transparent';
  }

  // GPT image models return base64 by default; dall-e-2 can return hosted URLs.
  if (!isGptImageModel(model)) {
    params.response_format = 'url';
  }

  try {
    return await openai.images.edit(params);
  } catch (firstErr) {
    const fallback = 'dall-e-2';
    if (model === fallback) throw firstErr;
    // Retry once with dall-e-2 + URL (broad compatibility) if primary model fails.
    const image2 = await toFile(fs.createReadStream(prepPngPath), 'input.png', { type: 'image/png' });
    const fallbackParams = {
      model: fallback,
      image: image2,
      prompt,
      n: 1,
      size: '1024x1024',
      response_format: 'url',
    };
    // dall-e-2 does not support background: 'transparent' the same way; rely on prompt for cutout look.
    return await openai.images.edit(fallbackParams);
  }
}

function extractImageUrl(result, req) {
  const item = result.data && result.data[0];
  if (!item) throw new Error('OpenAI returned no image data');

  if (item.url) return item.url;

  if (item.b64_json) {
    const buf = Buffer.from(item.b64_json, 'base64');
    const id = crypto.randomUUID();
    const filename = `${id}.png`;
    const out = path.join(EDITED_DIR, filename);
    fs.writeFileSync(out, buf);
    return `${getPublicBaseUrl(req)}/edited/${filename}`;
  }

  throw new Error('OpenAI response had neither url nor b64_json');
}

ensureDirs();

const app = express();
app.use(express.json());

app.use(
  '/edited',
  express.static(EDITED_DIR, {
    fallthrough: false,
    setHeaders(res) {
      res.setHeader('Cache-Control', 'public, max-age=3600');
    },
  }),
);

const upload = multer({
  dest: UPLOAD_DIR,
  limits: { fileSize: 25 * 1024 * 1024 },
});

/**
 * @param {import('express').Request} req
 * @param {import('express').Response} res
 * @param {string | null} fixedTool When set (e.g. remove_bg), skips client tool field — used by /api/remove-background.
 */
async function handleEditImage(req, res, fixedTool) {
  let multerPath = req.file && req.file.path;
  let prepPath;

  try {
    if (!process.env.OPENAI_API_KEY || !String(process.env.OPENAI_API_KEY).trim()) {
      res.status(503).json({
        success: false,
        error: 'Server misconfiguration: OPENAI_API_KEY is not set',
      });
      return;
    }

    const tool = fixedTool || ((req.body && req.body.tool) || '');
    if (!VALID_TOOLS.has(tool)) {
      res.status(400).json({
        success: false,
        error: `Invalid or missing tool. Expected one of: ${[...VALID_TOOLS].join(', ')}`,
      });
      return;
    }

    if (!req.file) {
      res.status(400).json({ success: false, error: 'Missing image file (field: image)' });
      return;
    }

    const bodyPrompt = req.body && req.body.prompt;
    const prompt = buildEditPrompt(tool, bodyPrompt);

    prepPath = await preparePngForEdit(multerPath);

    const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
    const result = await runImageEdit(openai, { prepPngPath: prepPath, prompt, tool });
    const imageUrl = extractImageUrl(result, req);

    res.json({ success: true, imageUrl });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    console.error(fixedTool ? '[remove-background]' : '[edit-image]', err);
    res.status(500).json({ success: false, error: message || 'Image edit failed' });
  } finally {
    try {
      if (multerPath && fs.existsSync(multerPath)) fs.unlinkSync(multerPath);
    } catch (_) {}
    try {
      if (prepPath && fs.existsSync(prepPath)) fs.unlinkSync(prepPath);
    } catch (_) {}
  }
}

function sendEditHandlerError(res, err) {
  const message = err instanceof Error ? err.message : String(err);
  console.error(err);
  if (!res.headersSent) {
    res.status(500).json({ success: false, error: message || 'Image edit failed' });
  }
}

app.post('/api/edit-image', upload.single('image'), (req, res) => {
  handleEditImage(req, res, null).catch((err) => sendEditHandlerError(res, err));
});

/** Dedicated remove-background entry (multipart: image, optional prompt). Tool is always remove_bg. */
app.post('/api/remove-background', upload.single('image'), (req, res) => {
  handleEditImage(req, res, 'remove_bg').catch((err) => sendEditHandlerError(res, err));
});

/**
 * Generate a new image based on an uploaded image + text prompt using DALL-E.
 * Multipart fields: image (required), prompt (required), size (optional).
 */
app.post('/api/generate-image', upload.single('image'), async (req, res) => {
  let multerPath = req.file && req.file.path;

  try {
    if (!process.env.OPENAI_API_KEY) {
      res.status(503).json({
        success: false,
        error: 'Server misconfiguration: OPENAI_API_KEY is not set',
      });
      return;
    }

    if (!req.file) {
      res.status(400).json({ success: false, error: 'Missing image file (field: image)' });
      return;
    }

    const prompt = req.body && req.body.prompt;
    if (!prompt || prompt.trim() === '') {
      res.status(400).json({ success: false, error: 'Missing or empty prompt' });
      return;
    }

    const size = req.body && req.body.size ? req.body.size : '1024x1024';
    const validSizes = ['256x256', '512x512', '1024x1024', '1792x1024', '1024x1792'];
    if (!validSizes.includes(size)) {
      res.status(400).json({
        success: false,
        error: `Invalid size. Must be one of: ${validSizes.join(', ')}`,
      });
      return;
    }

    const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

    const response = await openai.images.generate({
      model: 'dall-e-3',
      prompt: prompt.trim(),
      n: 1,
      size: size,
      quality: 'standard',
      response_format: 'url',
    });

    const item = response.data && response.data[0];
    if (!item || !item.url) {
      throw new Error('OpenAI returned no image data');
    }

    res.json({ success: true, imageUrl: item.url });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    console.error('[generate-image]', err);
    res.status(500).json({ success: false, error: message || 'Image generation failed' });
  } finally {
    try {
      if (multerPath && fs.existsSync(multerPath)) fs.unlinkSync(multerPath);
    } catch (_) {}
  }
});

/** Simple health check */
app.get('/api/health', (_req, res) => {
  res.json({ ok: true });
});

app.listen(PORT, () => {
  console.log(`Photo editor API listening on http://0.0.0.0:${PORT}`);
  console.log(`Edit endpoint: POST /api/edit-image (multipart: tool, image, optional prompt)`);
  console.log(`Remove BG endpoint: POST /api/remove-background (multipart: image, optional prompt)`);
  console.log(`Generate endpoint: POST /api/generate-image (multipart: image, prompt, optional size)`);
  if (!process.env.PUBLIC_BASE_URL || !String(process.env.PUBLIC_BASE_URL).trim()) {
    console.warn(
      '[config] PUBLIC_BASE_URL is unset — imageUrl for base64 results uses request Host. ' +
        'Set PUBLIC_BASE_URL to http://10.0.2.2:' +
        PORT +
        ' (emulator) or your LAN IP for physical devices.',
    );
  }
});
