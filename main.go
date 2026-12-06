package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
)

type Class struct {
	ID        int
	Name      string
	Sentences []string
}

type Model struct {
	Classes []Class
	Vocab   map[string]int // word -> id
	Matrix  [][]int        // [class][word id] -> count
	Totals  []int          // total word count per class
}

// LoadDataset reads data.json: {"class name": ["sentence", ...], ...}
func LoadDataset(path string) ([]Class, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}

	var data map[string][]string
	if err := json.Unmarshal(raw, &data); err != nil {
		return nil, err
	}

	// Go map order is random; sort names so class IDs stay stable
	names := make([]string, 0, len(data))
	for name := range data {
		names = append(names, name)
	}
	sort.Strings(names)

	classes := make([]Class, 0, len(names))
	for i, name := range names {
		classes = append(classes, Class{ID: i, Name: name, Sentences: data[name]})
	}
	return classes, nil
}

func tokenize(s string) []string {
	return strings.Fields(s)
}

// Train builds the vocabulary and the [class x word] count matrix.
func Train(classes []Class) *Model {
	vocab := make(map[string]int)
	for _, c := range classes {
		for _, s := range c.Sentences {
			for _, w := range tokenize(s) {
				if _, ok := vocab[w]; !ok {
					vocab[w] = len(vocab)
				}
			}
		}
	}

	matrix := make([][]int, len(classes))
	totals := make([]int, len(classes))
	for i, c := range classes {
		matrix[i] = make([]int, len(vocab))
		for _, s := range c.Sentences {
			for _, w := range tokenize(s) {
				matrix[i][vocab[w]]++
				totals[i]++
			}
		}
	}

	return &Model{Classes: classes, Vocab: vocab, Matrix: matrix, Totals: totals}
}

// Predict returns the best class name and the log-score of every class.
func (m *Model) Predict(sentence string) (string, map[string]float64) {
	V := float64(len(m.Vocab))
	scores := make(map[string]float64, len(m.Classes))

	best := ""
	bestScore := math.Inf(-1)

	for i, c := range m.Classes {
		score := 0.0
		for _, w := range tokenize(sentence) {
			id, ok := m.Vocab[w]
			if !ok {
				continue // unknown words are ignored
			}
			// Laplace smoothing
			p := (float64(m.Matrix[i][id]) + 1) / (float64(m.Totals[i]) + V)
			score += math.Log(p)
		}
		scores[c.Name] = score
		if score > bestScore {
			bestScore = score
			best = c.Name
		}
	}
	return best, scores
}

func main() {
	classes, err := LoadDataset("data.json")
	if err != nil {
		panic(err)
	}

	model := Train(classes)

	fmt.Println("vocab size:", len(model.Vocab))
	for i, c := range model.Classes {
		fmt.Printf("class %d (%s): %d sentences, %d words\n",
			c.ID, c.Name, len(c.Sentences), model.Totals[i])
	}

	// a few rows of the matrix, like the table in the example
	for _, w := range []string{"گل", "زد", "دلار", "را", "کن"} {
		id, ok := model.Vocab[w]
		if !ok {
			continue
		}
		fmt.Printf("id=%d  %-6s", id, w)
		for i := range model.Classes {
			fmt.Printf("  %s=%d", model.Classes[i].Name, model.Matrix[i][id])
		}
		fmt.Println()
	}

	tests := []string{
		"گل زد تیم",
		"برنج را سرخ کن",
		"قیمت دلار و طلا بالا رفت",
	}
	for _, t := range tests {
		label, scores := model.Predict(t)
		fmt.Printf("\n%q -> %s\n%v\n", t, label, scores)
	}
}