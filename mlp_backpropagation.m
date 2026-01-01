% =========================================================================
% Multi-Layer Perceptron with Incremental Backpropagation
% =========================================================================
% Implementation of a 2-3-1 neural network with:
%   - Sparse connections from input to hidden layer
%   - Skip connections from input to output layer
%   - Sigmoid activation for hidden layer
%   - Linear activation for output layer
%   - Learning rate: 0.2
%
% Author: Jinwei Feng
% Date: 2026-01-01
% =========================================================================
clear; clc

% Network architecture
n_inputs = 2;      % Number of input neurons
n_hidden = 3;      % Number of hidden neurons
n_outputs = 1;     % Number of output neurons

% Setup node indexing (unified array approach like pseudocode)
% Node indices: [1..n_inputs=inputs, n_inputs+1..n_inputs+n_hidden=hidden, last=output]
input_idx_start = 1;
input_idx_end = n_inputs;
hidden_idx_start = input_idx_end + 1;
hidden_idx_end = hidden_idx_start + n_hidden - 1;
output_idx = hidden_idx_end + 1;
n_nodes = output_idx;

% Initialize node values array
node_value = zeros(n_nodes, 1);
beta = zeros(n_nodes, 1);

% Setup initial weights and parameters
ita = 0.2;  % Learning rate (η)
% Weight matrix: weight(i,j) = connection from node j to node i
% Using square matrix (unconnected weights remain at 0)
weight = zeros(n_nodes, n_nodes);

% Direct weight initialization
% Indices: [1=x1, 2=x2, 3=h1, 4=h2, 5=h3, 6=out]
% Input to hidden
weight(3, 1) = 0.2;    % w1: x1->h1
weight(4, 1) = -0.3;   % w3: x1->h2
weight(4, 2) = 0.2;    % w4: x2->h2
weight(5, 2) = 0.3;    % w6: x2->h3

% Hidden to output
weight(6, 3) = 0.2;    % w9: h1->out
weight(6, 4) = -0.1;   % w8: h2->out
weight(6, 5) = 0.1;    % w7: h3->out

% Input to output direct
weight(6, 1) = -0.2;   % w2: x1->out
weight(6, 2) = -0.1;   % w5: x2->out

% Create mask for trainable connections (9 edges total)
mask = zeros(n_nodes);  % Default: do not train
mask(3, 1) = 1;  % w1: x1->h1
mask(4, 1) = 1;  % w3: x1->h2
mask(4, 2) = 1;  % w4: x2->h2
mask(5, 2) = 1;  % w6: x2->h3
mask(6, 3) = 1;  % w9: h1->out
mask(6, 4) = 1;  % w8: h2->out
mask(6, 5) = 1;  % w7: h3->out
mask(6, 1) = 1;  % w2: x1->out
mask(6, 2) = 1;  % w5: x2->out

X = [0 1; 1 0]; % Input examples
Y = [1; 1]; % Desired outputs

fprintf('Initial weights:\n');
fprintf('  w_1: %.4f\n', weight(hidden_idx_start, input_idx_start));
fprintf('  w_2: %.4f\n', weight(output_idx, input_idx_start));
fprintf('  w_3: %.4f\n', weight(hidden_idx_start+1, input_idx_start));
fprintf('  w_4: %.4f\n', weight(hidden_idx_start+1, input_idx_start+1));
fprintf('  w_5: %.4f\n', weight(output_idx, input_idx_start+1));
fprintf('  w_6: %.4f\n', weight(hidden_idx_start+2, input_idx_start+1));
fprintf('  w_7: %.4f\n', weight(output_idx, hidden_idx_start+2));
fprintf('  w_8: %.4f\n', weight(output_idx, hidden_idx_start+1));
fprintf('  w_9: %.4f\n', weight(output_idx, hidden_idx_start));
fprintf('\nTraining vectors:\n');
disp(table(X(:,1), X(:,2), Y, 'VariableNames', {'x_1', 'x_2', 'Out'}))
fprintf('\n-------------------------\n');

% After each example, display:
%   - Outputs from each network node during forward pass
%   - Errors (betas) at each network node during backward pass
%   - Weight changes (deltas) and weight updates after each example
for example_idx = 1:size(X, 1)
    % Save weights before update for comparison
    weight_before = weight;
    net_hidden = zeros(n_hidden, 1);  % Store net input for each hidden unit

    % ===== FORWARD PROPAGATION =====
    % Copy pattern to input nodes
    for i = 1:n_inputs
        node_value(input_idx_start + i - 1) = X(example_idx, i);
    end

    % Compute outputs for hidden nodes with sigmoid activation
    for i = hidden_idx_start:hidden_idx_end
        sum_input = 0;
        for j = 1:i-1  % Only consider preceding nodes
            sum_input = sum_input + weight(i, j) * node_value(j);
        end
        net_hidden(i - hidden_idx_start + 1) = sum_input;  % Store net input
        node_value(i) = 1 / (1 + exp(-sum_input));  % Sigmoid activation
    end

    % Output node with linear activation
    sum_input = 0;
    for j = 1:output_idx-1
        sum_input = sum_input + weight(output_idx, j) * node_value(j);
    end
    node_value(output_idx) = sum_input;  % Linear activation

    % ===== BACKWARD PROPAGATION =====
    % Calculate beta (error gradient) for output node
    error = Y(example_idx) - node_value(output_idx);
    beta(output_idx) = error;  % For linear activation, derivative is 1

    % Calculate betas for hidden nodes, working backwards
    for i = hidden_idx_end:-1:hidden_idx_start
        beta(i) = 0;
        % Sum contributions from all subsequent nodes
        for k = i+1:n_nodes
            beta(i) = beta(i) + weight(k, i) * beta(k);
        end
        % Multiply by sigmoid derivative: σ'(x) = σ(x)(1-σ(x))
        beta(i) = beta(i) * node_value(i) * (1 - node_value(i));
    end

    % ===== WEIGHT UPDATE =====
    % Update all weights using gradient descent: w_new = w_old + η * β * input
    for i = 1:n_nodes
        for j = 1:n_nodes
            if mask(i, j)  % Only update allowed connections
                delta_w = ita * beta(i) * node_value(j);
                weight(i, j) = weight(i, j) + delta_w;
            end
        end
    end

    % ===== DISPLAY RESULTS =====
    fprintf('\nInput example %d:\n', example_idx);
    fprintf('  x_1: %.4f\n', X(example_idx, 1));
    fprintf('  x_2: %.4f\n', X(example_idx, 2));
    fprintf('  Out: %.4f\n', Y(example_idx));

    fprintf('\nWeights before update:\n');
    fprintf('  w_1: %.4f\n', weight_before(hidden_idx_start, input_idx_start));
    fprintf('  w_2: %.4f\n', weight_before(output_idx, input_idx_start));
    fprintf('  w_3: %.4f\n', weight_before(hidden_idx_start+1, input_idx_start));
    fprintf('  w_4: %.4f\n', weight_before(hidden_idx_start+1, input_idx_start+1));
    fprintf('  w_5: %.4f\n', weight_before(output_idx, input_idx_start+1));
    fprintf('  w_6: %.4f\n', weight_before(hidden_idx_start+2, input_idx_start+1));
    fprintf('  w_7: %.4f\n', weight_before(output_idx, hidden_idx_start+2));
    fprintf('  w_8: %.4f\n', weight_before(output_idx, hidden_idx_start+1));
    fprintf('  w_9: %.4f\n', weight_before(output_idx, hidden_idx_start));

    fprintf('\nForward pass\n');
    fprintf('\nInputs (net values):\n');
    fprintf('  net_1: %.4f\n  net_2: %.4f\n  net_3: %.4f\n', ...
        net_hidden(1), net_hidden(2), net_hidden(3));

    fprintf('\nOutputs:\n');
    fprintf('  y_1: %.4f\n  y_2: %.4f\n  y_3: %.4f\n', ...
        node_value(hidden_idx_start), node_value(hidden_idx_start+1), node_value(hidden_idx_start+2));
    fprintf('  y_Out: %.4f\n', node_value(output_idx));

    fprintf('\nBackward pass\n');
    fprintf('\nBetas:\n');
    fprintf('  beta_Out: %.4f\n', beta(output_idx));
    fprintf('  beta_1: %.4f\n  beta_2: %.4f\n  beta_3: %.4f\n', ...
        beta(hidden_idx_start), beta(hidden_idx_start+1), beta(hidden_idx_start+2));

    fprintf('\nWeight updates\n');
    fprintf('\nDeltas:\n');
    fprintf('  delta_w_1: %.4f\n', weight(hidden_idx_start, input_idx_start) - weight_before(hidden_idx_start, input_idx_start));
    fprintf('  delta_w_2: %.4f\n', weight(output_idx, input_idx_start) - weight_before(output_idx, input_idx_start));
    fprintf('  delta_w_3: %.4f\n', weight(hidden_idx_start+1, input_idx_start) - weight_before(hidden_idx_start+1, input_idx_start));
    fprintf('  delta_w_4: %.4f\n', weight(hidden_idx_start+1, input_idx_start+1) - weight_before(hidden_idx_start+1, input_idx_start+1));
    fprintf('  delta_w_5: %.4f\n', weight(output_idx, input_idx_start+1) - weight_before(output_idx, input_idx_start+1));
    fprintf('  delta_w_6: %.4f\n', weight(hidden_idx_start+2, input_idx_start+1) - weight_before(hidden_idx_start+2, input_idx_start+1));
    fprintf('  delta_w_7: %.4f\n', weight(output_idx, hidden_idx_start+2) - weight_before(output_idx, hidden_idx_start+2));
    fprintf('  delta_w_8: %.4f\n', weight(output_idx, hidden_idx_start+1) - weight_before(output_idx, hidden_idx_start+1));
    fprintf('  delta_w_9: %.4f\n', weight(output_idx, hidden_idx_start) - weight_before(output_idx, hidden_idx_start));

    fprintf('\nUpdated weights:\n');
    fprintf('  w_1: %.4f\n', weight(hidden_idx_start, input_idx_start));
    fprintf('  w_2: %.4f\n', weight(output_idx, input_idx_start));
    fprintf('  w_3: %.4f\n', weight(hidden_idx_start+1, input_idx_start));
    fprintf('  w_4: %.4f\n', weight(hidden_idx_start+1, input_idx_start+1));
    fprintf('  w_5: %.4f\n', weight(output_idx, input_idx_start+1));
    fprintf('  w_6: %.4f\n', weight(hidden_idx_start+2, input_idx_start+1));
    fprintf('  w_7: %.4f\n', weight(output_idx, hidden_idx_start+2));
    fprintf('  w_8: %.4f\n', weight(output_idx, hidden_idx_start+1));
    fprintf('  w_9: %.4f\n', weight(output_idx, hidden_idx_start));
    fprintf('\n-------------------------\n');
end