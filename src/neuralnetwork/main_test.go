package neuralnetwork

import (
	"math"
	"slices"
	"testing"
)

func TestBackpropagateNoHiddenLayers(t *testing.T) {
	nn := InitNetwork(2, nil, 1, nil, "linear")
	nn.OutputWeights[0] = []float64{0.5, 0.25}
	input := []float64{2, -1}

	hidden, output := nn.FeedForward(input)
	if len(hidden) != 0 || !slices.Equal(output, []float64{0.75}) {
		t.Fatalf("got hidden %v, output %v; want no hidden outputs and [0.75]", hidden, output)
	}

	// With no hidden layer the weight update uses the original input.
	nn.Backpropagate(input, []float64{-0.25}, hidden, output, 0.125)
	if !slices.Equal(nn.OutputWeights[0], []float64{0.25, 0.375}) || nn.OutputBiases[0] != -0.125 {
		t.Fatalf("got weights %v, bias %v; want [0.25 0.375], -0.125", nn.OutputWeights[0], nn.OutputBiases[0])
	}
}

func TestBackpropagateSingleNeuronPerLayer(t *testing.T) {
	nn := InitNetwork(1, []int{1}, 1, []string{"linear"}, "linear")
	nn.HiddenWeights[0][0][0] = 0.5
	nn.OutputWeights[0][0] = -1
	input := []float64{2}
	target := []float64{0.5}

	hidden, output := nn.FeedForward(input)
	if len(hidden) != 1 || !slices.Equal(hidden[0], []float64{1}) || !slices.Equal(output, []float64{-1}) {
		t.Fatalf("got hidden %v, output %v; want [[1]], [-1]", hidden, output)
	}

	// The negative output weight reverses the sign of the hidden delta.
	nn.Backpropagate(input, target, hidden, output, 0.125)
	if nn.HiddenWeights[0][0][0] != 0.125 || nn.OutputWeights[0][0] != -0.8125 {
		t.Fatalf("got weights %v, %v; want 0.125, -0.8125", nn.HiddenWeights, nn.OutputWeights)
	}
	_, updated := nn.FeedForward(input)
	if !(math.Abs(updated[0]-target[0]) < math.Abs(output[0]-target[0])) {
		t.Errorf("prediction did not move toward %v: %v -> %v", target, output, updated)
	}
}
