% PCA Image Compression with Break-even Analysis & 8x8 Block DCT Comparison
clear; clc; close all;
%% Step 1: Image Representation
img = imread('file_path');
if size(img, 3) == 3
    img = rgb2gray(img);
end
A = double(img);
[rows, cols] = size(A);
%% Flattened Matrix Display
% Flattening the matrix (converting 2D to 1D column vector)
flattened_A = A(:);

fprintf('--- Flattened Original Matrix (Snippet) ---\n');

fprintf('Total number of pixels: %d\n', length(flattened_A));
% Displaying the first 20 elements as an example
disp(flattened_A(1:20));

%% Step 2: PCA Processing (Computed ONCE outside the k loop)
tic;
mean_vec = mean(A);
A_corrected = A - mean_vec;
C = cov(A_corrected);
[V, D] = eig(C);
eigenvalues = diag(D);
[sorted_eigenvalues, idx] = sort(eigenvalues, 'descend');
sorted_eigenvectors = V(:, idx);
pca_time = toc;
fprintf('PCA decomposition time: %.4f s\n\n', pca_time);

%% Step 2b: 8x8 Block DCT Transform (Computed ONCE outside the k loop)
% Pad image to multiples of 8 if needed so 8x8 block partitioning is exact
dct_tic = tic;
pad_r = mod(8 - mod(rows, 8), 8);
pad_c = mod(8 - mod(cols, 8), 8);
% using the original image and repeat the last row/column
A_padded = padarray(A, [pad_r, pad_c], 'replicate', 'post');
[p_rows, p_cols] = size(A_padded);
n_blocks_r = p_rows / 8;
n_blocks_c = p_cols / 8;
num_blocks = n_blocks_r * n_blocks_c;
% Compute 2D DCT on each 8x8 block (using blockproc if available)
if exist('blockproc', 'file') == 2
    dct_blocks = blockproc(A_padded, [8, 8], @(b) dct2(b.data));
else
    dct_blocks = zeros(p_rows, p_cols);
    for br = 1:n_blocks_r
        r_idx = (br - 1) * 8 + (1:8);
        for bc = 1:n_blocks_c
            c_idx = (bc - 1) * 8 + (1:8);
            dct_blocks(r_idx, c_idx) = dct2(A_padded(r_idx, c_idx));
        end
    end
end
dct_time = toc(dct_tic);
fprintf('8x8 Block DCT transform time: %.4f s\n\n', dct_time);

%% Step 3: Break-even Analysis & k Values from Reference
k_breakeven = floor(((rows * cols) / 8 - cols) / (rows + cols));
% Clamp k_breakeven to [1, min(rows, cols)] in case formula yields out-of-range 
values
k_breakeven_clamped = max(1, min(k_breakeven, min(rows, cols)));
k_preset = [5, 10, 15, 20, 25, 30, 40, 60, 80, 100];
k_values = unique(sort([k_preset, k_breakeven_clamped]));
% Keep only valid k values within available principal components
k_values = k_values(k_values >= 1 & k_values <= size(sorted_eigenvectors, 2));
max_k = max(k_values);
W_max = sorted_eigenvectors(:, 1:max_k); % Pre-slice up to max k once
original_memory_kb = (rows * cols) / 1024;
orig_uint8 = uint8(A);
num_k = numel(k_values);
total_padded_coeffs = p_rows * p_cols;
% Preallocate result arrays for speed
pca_mse_vals = zeros(1, num_k);
dct_mse_vals = zeros(1, num_k);
n_keep_vals = zeros(1, num_k);
comp_mem_kb = zeros(1, num_k);
comp_rate = zeros(1, num_k);
pca_recovered_imgs = zeros(rows, cols, num_k, 'uint8');
dct_recovered_imgs = zeros(rows, cols, num_k, 'uint8');

%% Step 4-6: Loop Over Target k Values (PCA vs. 8x8 Block DCT)
loop_tic = tic;
fprintf('--- PCA vs. 8x8 Block DCT Compression & MSE ---\n');
fprintf('Break-even point (k_max): %d\n', k_breakeven);
fprintf('Original Image Size: %.2f KB\n\n', original_memory_kb);
fprintf('%6s | %10s | %11s | %8s | %10s | %10s | %10s\n', ...
    'k', 'Mem (KB)', 'Comp Rate %', 'n_keep', 'PCA MSE', '8x8 DCT MSE', 'Status');

fprintf('%s\n', repmat('-', 1, 82));

for i = 1:num_k
    k = k_values(i);
    % --- PCA Memory Calculation (computed first so DCT matches storage) --
    elements_to_store = (cols * k) + (rows * k) + cols;
    compressed_memory_kb = (elements_to_store * 8) / 1024;
    compression_rate = (1 - (compressed_memory_kb / original_memory_kb)) * 100;
    comp_mem_kb(i) = compressed_memory_kb;
    comp_rate(i) = compression_rate;
    % Status label: only AT/ABOVE when strictly past break-even (or when rate <= 0)
    if k < k_breakeven && compression_rate > 0
        status = 'SAVES';
    elseif k == k_breakeven
        status = 'BREAK-EVEN';
    else
        status = 'AT/ABOVE';
    end

    % --- PCA Reconstruction --
    W_k = W_max(:, 1:k);
    final_data = A_corrected * W_k;
    A_pca_rec = (final_data * W_k') + mean_vec;
    A_pca_img = uint8(A_pca_rec);
    pca_recovered_imgs(:, :, i) = A_pca_img;
    diff_pca = double(orig_uint8) - double(A_pca_img);
    pca_mse = mean(diff_pca(:).^2);
    pca_mse_vals(i) = pca_mse;
% --- 8x8 Block DCT Reconstruction (Match PCA storage budget) --
    n_keep = floor(elements_to_store * 8 / 12);
    n_keep = max(0, min(n_keep, total_padded_coeffs));
    n_keep_vals(i) = n_keep;
% keeping the n_keep largest coefficients in the whole image
    [~, order] = sort(abs(dct_blocks(:)), 'descend');
    dct_truncated = zeros(p_rows, p_cols);
    dct_truncated(order(1:n_keep)) = dct_blocks(order(1:n_keep));
% Inverse 8x8 DCT and crop back to original image dimensions
if exist('blockproc', 'file') == 2
        A_dct_padded = blockproc(dct_truncated, [8, 8], @(b) idct2(b.data));
else
        A_dct_padded = zeros(p_rows, p_cols);
for br = 1:n_blocks_r
            r_idx = (br - 1) * 8 + (1:8);
for bc = 1:n_blocks_c
                c_idx = (bc - 1) * 8 + (1:8);
                A_dct_padded(r_idx, c_idx) = idct2(dct_truncated(r_idx, c_idx));
end
end
end
% no mean_vec in this portion since the DCT now uses the original image
    A_dct_rec = A_dct_padded(1:rows, 1:cols);
    A_dct_img = uint8(A_dct_rec);
    dct_recovered_imgs(:, :, i) = A_dct_img;
    diff_dct = double(orig_uint8) - double(A_dct_img);
    dct_mse = mean(diff_dct(:).^2);
    dct_mse_vals(i) = dct_mse;
    fprintf('%6d | %10.2f | %10.2f%% | %8d | %10.4f | %11.4f | %10s\n', ...
        k, compressed_memory_kb, compression_rate, n_keep, pca_mse, dct_mse, status);
end

fprintf('\nTotal loop time for %d k values: %.4f s\n', num_k, toc(loop_tic));

%% Visualization
% 1. Montage of Original + PCA Reconstructed Images
% Create a new figure window for displaying PCA image comparisons side-by-side
figure('Name', 'PCA Reconstructions Across k');
% Automatically arrange subplots into a clean, responsive grid with minimal 
whitespace
tiledlayout('flow', 'Padding', 'compact', 'TileSpacing', 'compact');
% First tile: Display the uncompressed original grayscale image as a visual baseline
nexttile;
imshow(orig_uint8);
title(sprintf('Original (%.1f KB)', original_memory_kb));
% Loop through each tested k value and display its PCA-reconstructed image in the 
next grid tile
for i = 1:num_k
    nexttile;
    imshow(pca_recovered_imgs(:, :, i));
    % Add a '[BE]' tag to highlight which reconstruction corresponds to the break
even point
    tag = '';
    if k_values(i) == k_breakeven_clamped
        tag = ' [BE]';
    end
    % Label each tile with its k value, break-even marker (if applicable), and PCA 
storage size in KB
    title(sprintf('PCA k=%d%s (%.1f KB)', k_values(i), tag, comp_mem_kb(i)));
end

% 2. Montage of 8x8 Block DCT Reconstructed Images Across k
% Create a figure window to visually inspect 8x8 block DCT reconstructions matched 
to storage
figure('Name', '8x8 Block DCT Reconstructions Across Storage');
tiledlayout('flow', 'Padding', 'compact', 'TileSpacing', 'compact');
% First tile: Show the original image for side-by-side reference
nexttile;
imshow(orig_uint8);
title(sprintf('Original (%.1f KB)', original_memory_kb));
% Loop through each k value and plot the corresponding 8x8 DCT reconstruction
for i = 1:num_k
    nexttile;
    imshow(dct_recovered_imgs(:, :, i));
    title(sprintf('DCT n=%d (%.1f KB)', n_keep_vals(i), comp_mem_kb(i)));
end

% 3. MSE vs. Storage (KB) and PCA Compression Rate (%)
% Sort by storage (KB) in case break-even k shifts ordering
[mem_sorted, sort_idx] = sort(comp_mem_kb);
pca_mse_sorted = pca_mse_vals(sort_idx);
dct_mse_sorted = dct_mse_vals(sort_idx);
comp_rate_sorted = comp_rate(sort_idx);
% Create a figure plotting MSE against Storage (KB) on the x-axis
figure('Name', 'MSE vs. Storage (KB)');
% Activate left y-axis to compare PCA MSE and 8x8 DCT MSE
yyaxis left
plot(mem_sorted, pca_mse_sorted, '-o', 'LineWidth', 1.5, 'DisplayName', 'PCA MSE');
hold on;
plot(mem_sorted, dct_mse_sorted, '--d', 'LineWidth', 1.5, 'DisplayName', '8x8 DCT MSE');
hold off;
ylabel('Mean Squared Error (MSE)');
% Activate right y-axis to plot PCA Compression Rate (%) across storage sizes
yyaxis right
plot(mem_sorted, comp_rate_sorted, '-s', 'LineWidth', 1.5, 'DisplayName', 'PCA Comp Rate (%)');
ylabel('PCA Compression Rate (%)');
% Add axis labels, legend, title, and gridlines for clarity
xlabel('Storage (KB)');
title('Reconstruction Error (MSE) vs. Storage (KB)');
legend('Location', 'best');
grid on;

