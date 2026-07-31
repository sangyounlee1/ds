#!/bin/bash
# cld_extract_v3 환경 설정 스크립트
# 사용법: bash setup.sh

set -e

echo "=== 시스템 폰트 설치 ==="
apt-get update -qq
apt-get install -y --no-install-recommends \
    fonts-liberation \
    fonts-dejavu-core \
    fonts-noto-core
fc-cache -f
echo "폰트 설치 완료"

echo ""
echo "=== Python 의존성 설치 ==="
pip install -r requirements.txt
echo "의존성 설치 완료"

echo ""
echo "=== 설치 확인 ==="
python -c "
from pdf_oxide import PdfDocument, ExtractionProfile
import pdfplumber
print('pdf-oxide:', __import__('pdf_oxide').__version__)
print('pdfplumber OK')
print('설치 완료!')
"
