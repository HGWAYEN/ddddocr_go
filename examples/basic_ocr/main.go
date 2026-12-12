package main

import (
	"fmt"
	"log"
	"os"

	ddddocr "github.com/HGWAYEN/ddddocr_go"
)

func main() {
	if len(os.Args) < 2 {
		log.Fatalf("usage: %s <image_path>", os.Args[0])
	}

	ocr, err := ddddocr.New()
	if err != nil {
		log.Fatalf("init failed: %v", err)
	}
	defer ocr.Close()

	text, err := ocr.ClassificationFile(os.Args[1])
	if err != nil {
		log.Fatalf("classification failed: %v", err)
	}
	fmt.Printf("OCR result: %s\n", text)
}
