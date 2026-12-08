# Transformer Observatory

Explore a working transformer decoder as a rotatable, exploded 3D assembly. Click a component to see what it does and inspect the numbers it computed for the current sentence. The miniature model runs in the browser with bundled weights.

[Open the hosted Observatory](https://transformer.eoooio.chatgpt.site) · [Explore the companion LLM Lab](https://llm.eoooio.chatgpt.site/)

## Run locally

From the repository root, start a static HTTP server:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open [localhost:8000](http://localhost:8000/). The checked-in files are ready to serve. Three.js, its controls, and the model weights are bundled locally. Serving over HTTP lets the browser load the JavaScript modules.

## A first experiment

1. Read **How to read the model**, then open **Meet the components**. Choose **Causal attention** in Block 1 to focus the camera on its two heads.
2. With *the dog near the gate* selected, open **Inspect values**. The inspector shows how the first head at the final token distributes attention across the input.
3. Switch to *the cat near the gate*. The last word and the model weights stay the same. Compare the attention shares and watch the leading next token change from *barks* to *purrs*.
4. Choose **Trace the forward pass** to follow all 18 stages in order. Drag to orbit, scroll or pinch to zoom, or use the component selector and zoom buttons.

## What the assembly represents

The decoder maps token IDs to eight-dimensional embeddings and adds a fixed positional signal. Each of its two blocks applies RMS normalization, two-head causal self-attention, and a residual addition, followed by another normalization, a feed-forward network with ReLU, and a second residual addition. Final normalization and a vocabulary projection produce logits. Softmax turns those into the displayed probabilities.

The geometry is an instructional representation of those operations. The inspector reads activations, attention shares, and forecasts from the actual forward pass. The model uses a small vocabulary and preset sentences so visitors can compare individual computations.

## Source map

| File | Responsibility |
| --- | --- |
| `dist/index.html`, `dist/style.css` | Page layout, primer, inspector, and responsive styling |
| `dist/instrument.js` | Component definitions, primer navigation, sentence selection, live readouts, and trace playback |
| `dist/scene.js` | Three.js geometry, component picking, camera controls, and WebGL/SVG rendering |
| `dist/decoder.js` | Decoder forward pass and intermediate values used by the inspector |
| `dist/decoder-weights.js` | Bundled vocabulary and trained parameters |
| `dist/three.module.js`, `dist/OrbitControls.js`, `dist/SVGRenderer.js`, `dist/Projector.js` | Vendored Three.js r160 and rendering utilities |
| `.openai/hosting.json` | Existing Sites project binding and static output directory |

## Hosting and attribution

Any static web server can serve the contents of `dist/`. The Sites manifest identifies the existing Observatory deployment. For an independent copy, use your own hosting configuration.

The included Three.js distribution and utilities carry the [Three.js MIT license](dist/THREE-LICENSE.txt).
