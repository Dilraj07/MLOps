#!/usr/bin/env bash
# ==============================================================================
# One-Click Deployment to Hugging Face Spaces (100% Free, No Credit Card Needed)
# ==============================================================================
set -e

SPACE_NAME=${1:-"energy-rl-controller"}
echo "[*] Preparing deployment bundle for Hugging Face Spaces ($SPACE_NAME)..."

if ! command -v git &> /dev/null; then
    echo "[-] Git is required for Hugging Face Spaces deployment."
    exit 1
fi

echo "To deploy to Hugging Face Spaces:"
echo "1. Go to https://huggingface.co/new-space"
echo "2. Set Space Name: $SPACE_NAME"
echo "3. Select Space SDK: Streamlit (Public or Private)"
echo "4. Clone the space locally and copy app.py, configs/, models/, and requirements.txt:"
echo "   git clone https://huggingface.co/spaces/<your-username>/$SPACE_NAME /tmp/hf-space"
echo "   cp deploy/hf_spaces/README.md /tmp/hf-space/README.md"
echo "   cp app.py /tmp/hf-space/"
echo "   cp deploy/hf_spaces/requirements.txt /tmp/hf-space/requirements.txt"
echo "   cp -r configs /tmp/hf-space/"
echo "   cp -r models /tmp/hf-space/"
echo "   cp -r src /tmp/hf-space/"
echo "   cd /tmp/hf-space && git add . && git commit -m 'Deploy Energy RL Controller' && git push"
echo "[+] Your app will be live 24/7 at https://huggingface.co/spaces/<your-username>/$SPACE_NAME"

