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

	det, err := ddddocr.New(ddddocr.WithDetOnly())
	if err != nil {
		log.Fatalf("init failed: %v", err)
	}
	defer det.Close()

	bboxes, err := det.DetectionFile(os.Args[1])
	if err != nil {
		log.Fatalf("detection failed: %v", err)
	}
	fmt.Printf("Detected %d boxes:\n", len(bboxes))
	for i, b := range bboxes {
		fmt.Printf("  #%d: (%d, %d, %d, %d) [%dx%d]\n", i+1, b.XMin(), b.YMin(), b.XMax(), b.YMax(), b.Width(), b.Height())
	}
}
