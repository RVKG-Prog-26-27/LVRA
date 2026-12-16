"""
Recognition (inference): take an already trained network and read the text from an image.

This is the last step of the whole chain: "image -> the network outputs numbers -> the numbers are turned into
letters (CTC decoding) -> the finished text is printed".

    python infer.py --checkpoint checkpoints/crnn_best.pt --image line.png
"""

import argparse

import torch

from alphabet import NUM_CLASSES, alphabet_hash, decode_beam_search
from dataset import image_to_tensor, open_line_image, warn_if_preprocess_differs
from lm_decode import CharNgramLM, decode_beam_search_lm
from model import CRNN, load_model


def load_image(path: str) -> torch.Tensor:
    """Opens an image file and prepares it exactly as during training (scaled to TARGET_HEIGHT, converted to
    black and white, see dataset.image_to_uint8). Returns a tensor [1, 1, 64, W]: a "batch with one image" - the network always expects a batch,
    even when there is a single image."""
    return image_to_tensor(open_line_image(path)).unsqueeze(0)


def predict(model: CRNN, image_tensor: torch.Tensor, device: torch.device, beam_width: int = 5,
            lm: CharNgramLM | None = None, lm_alpha: float = 0.5, lm_beta: float = 1.0) -> str:
    """Runs the image through the network and returns the recognised text.
    With lm (a CharNgramLM from build_lm.py) the beam search also asks the Latvian language model (lm_decode.py)."""
    model.eval()  # "evaluation" mode (not training): the layers work in the stable mode
    with torch.no_grad():  # do not accumulate information for training - saves memory and time
        log_probs = model(image_tensor.to(device))  # [T, 1, C] - symbol probabilities at every step
        sequence_log_probs = log_probs.squeeze(1)   # drop the batch dimension: [T, 1, C] -> [T, C]
    if lm is not None:
        return decode_beam_search_lm(sequence_log_probs, lm, lm_alpha, lm_beta, beam_width)
    return decode_beam_search(sequence_log_probs, beam_width=beam_width)   # keeps several best CTC prefixes


# Runs only when the file is started directly ("python infer.py ...").
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)  # path to the file with the network weights
    parser.add_argument("--image", type=str, required=True)       # path to the image to read
    parser.add_argument("--beam-width", type=int, default=5, help="beam size for CTC beam search")
    parser.add_argument("--lm", type=str, default=None, help="character language model from build_lm.py")
    parser.add_argument("--lm-alpha", type=float, default=0.5, help="weight of the language model")
    parser.add_argument("--lm-beta", type=float, default=1.0, help="bonus per character")
    args = parser.parse_args()

    # Use the video card if there is one, otherwise the processor.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # load_model understands both checkpoint formats (and x_stride) and checks the alphabet.
    model = load_model(args.checkpoint, NUM_CLASSES, device, alphabet_hash())
    warn_if_preprocess_differs(model.meta, args.checkpoint)

    image_tensor = load_image(args.image)
    lm = CharNgramLM.load(args.lm) if args.lm else None
    if lm is not None and args.beam_width < 10:
        args.beam_width = 10   # the LM needs a few more candidates than plain beam search
    text = predict(model, image_tensor, device, beam_width=args.beam_width, lm=lm, lm_alpha=args.lm_alpha,
                   lm_beta=args.lm_beta)
    # !r prints the string "as in code" - in quotes, so spaces at the edges are visible.
    print(f"Text: {text!r}")
