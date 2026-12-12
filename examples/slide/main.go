package main

import (
	"fmt"
	"log"
	"os"

	ddddocr "github.com/HGWAYEN/ddddocr_go"
)

func main() {
	if len(os.Args) < 3 {
		log.Fatalf("usage: %s <target_image> <background_image>", os.Args[0])
	}

	target, err := os.ReadFile(os.Args[1])
	if err != nil {
		log.Fatalf("read target failed: %v", err)
	}
	bg, err := os.ReadFile(os.Args[2])
	if err != nil {
		log.Fatalf("read background failed: %v", err)
	}

	slide := ddddocr.NewSlide()
	res, err := slide.SlideMatch(target, bg, false)
	if err != nil {
		log.Fatalf("slide match failed: %v", err)
	}
	fmt.Printf("Match target: %v (x=%d, y=%d)\n", res.Target, res.TargetX, res.TargetY)
}
