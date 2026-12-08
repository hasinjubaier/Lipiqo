"""Layout annotations measured in points in the supplied edition. No question/answer pairs."""
SHA256 = '0ad5b52fa4b2788ce6e1d288882eab3b000ba5b307be7e7d0881de3834ab954e'

# (bottom of table, column boundaries, first baseline of each data row, normalized headers)
# Align spans by their left edge. Leave the top header out of the body.
TABLES = {
    '1.2.1': (163, [90,145,200,260,378], [105,118,131,143,156],
              ['House','Area (m²)','Bedrooms','Age (years)','Distance to centre (km)','Price ($1000)']),
    '1.3.1': (228, [142,230,315], [141,164,187,210],
              ['Paradigm','Training signal','Typical goal','Example algorithms']),
    '2.3.1': (667, [160,240,320], [621,631,641,651,661],
              ['Method','Cost per step','Stability','Typical use']),
    '3.5.1': (447, [172,270,344], [394,406,417,429,440],
              ['Property','Ordinary least squares','Ridge','Lasso']),
    '4.4.1': (570, [180,304], [471,494,517,529,540,563],
              ['Property','Generative','Discriminative']),
    '5.3.1': (616, [199,290], [591,604],
              ['Actual','Predicted positive','Predicted negative']),
    '5.3.2': (330, [118,282], [277,289,300,312,323],
              ['Measure','Calculation','Question answered']),
    '5.5.1': (191, [137,208,291], [115,150,184],
              ['Training error','Validation error','Diagnosis','Remedies']),
    '6.1.1': (244, [158,312], [168,179,202,225], ['Distance','Idea','Typical use']),
    '6.2.1': (552, [167,299], [488,499,511,523,534,546], ['Property','k-NN','Naïve Bayes']),
    '7.2.1': (389, [161,306], [335,347,358,370,381],
              ['Property','Bagging / random forest','Gradient boosting']),
    '7.3.1': (569, [164,318], [504,527,550], ['Kernel','Effect','Settings to tune']),
    '8.2.1': (168, [147,224], [104,115,138,150,161], ['Name','Output range','Typical role and notes']),
    '9.3.1': (320, [152,252,344], [210,233,256,279,302],
              ['Method','Output','How it is fitted','Main choice']),
    'A.1.1': (437, [156,217,271,329], [292,315,338,349,372,384,395,418],
              ['Algorithm','Interpretability','Needs scaling','Scales to big data','Best suited for']),
}

# Each note is an AI transcription from a rendered figure. It is paired with the PDF caption.
# The vector tree is also reconstructed in code to preserve all branch relationships.
FIGURES = {
    '1.5.1': (83, 'Define problem → collect and clean data → engineer features → train model → evaluate on validation set → tune hyperparameters. Tuning loops back to training. After tuning, do the final test set check once, then deploy and monitor. New data feed back into collection and cleaning.'),
    '2.2.1': (147, 'Left panel shows blue μ=0, σ=1, orange μ=0, σ=2 (widest), green μ=2, σ=0.7 (narrowest and tallest). The right panel shows upward-sloping elliptical contours with correlation ρ=0.7.'),
    '2.3.1': (204, 'The red star marks the minimum. The left trajectory with learning rate 0.1 curves smoothly to it. The right trajectory at 0.6 oscillates across the valley.'),
    '3.2.1': (47, 'The orange fitted line is y_hat = 1.91x + 3.43. Blue points are observations. Dotted vertical segments show residuals. This is the one-feature scatterplot, separate from the house-price example.'),
    '3.3.1': (97, 'Left to right, degree 1 underfits, degree 3 gives a good fit, degree 12 overfits. Blue dots show data, the dashed line the underlying pattern, and orange the fit.'),
    '3.4.1': (45, 'With increasing model complexity, blue squared bias falls, orange variance rises, and the grey noise floor stays flat. The red expected test error has an intermediate minimum marked by a vertical dashed line.'),
    '4.1.1': (45, 'The sigmoid crosses 0.5 at z=0. On the right the black diagonal line marks probability 0.5 between low probabilities in blue and high probabilities in red.'),
    '5.2.1': (45, 'Five rounds use four blue training folds and one orange validation fold each. Validation moves from fold 1 to 5. Average the five scores for the cross-validation score.'),
    '5.3.1': (45, 'The horizontal axis is false positive rate and the vertical axis is true positive rate. Blue logistic regression has AUC 0.86. Orange k-NN with k=15 has AUC 0.95. The dashed diagonal is random guessing.'),
    '5.5.1': (456, 'Blue training loss keeps falling. Orange validation loss reaches a minimum near the dashed early-stop marker around epoch 75 and then rises slightly. The widening gap signals overfitting. The epoch is approximate.'),
    '6.1.1': (488, 'Left to right, k=1 gives irregular overfitting regions, k=15 gives a smoother curved boundary, and k=75 oversmooths the boundary between the two crescents.'),
    '7.1.1': (405, 'The toy loan decision tree starts at the income question. Follow the labelled arrows to the terminal outcome.'),
    '7.1.2': (180, 'At class proportions 0 and 1 all three curves reach zero. At 0.5 entropy (blue, bits) and twice the Gini index (orange) reach 1. Misclassification (green) reaches 0.5. The plotted Gini curve is scaled by two.'),
    '7.3.1': (45, 'Left panel shows a linear maximum-margin hyperplane with dashed margins and circled support vectors. The right panel uses the RBF kernel for a curved boundary.'),
    '8.1.1': (44, 'Layer widths are 3 → 4 → 4 → 2. All units in adjacent layers connect. There are 36 connection weights (12 + 16 + 8) and 10 biases (4 + 4 + 2), totaling 46 parameters.'),
    '8.2.1': (430, 'Sigmoid crosses 0.5 at zero, tanh crosses the origin, ReLU is zero on the negative side, and dashed leaky ReLU has a small nonzero slope there. Both rectifiers coincide for positive inputs.'),
    '9.1.1': (435, 'Three panels show k-means with k=3 after 1, 2 and 10 iterations. The three black crosses mark centroids moving toward the three point clouds.'),
    '9.3.1': (239, 'PC1 follows the upward long axis of the cloud and PC2 is perpendicular. On the 8×8 digit scree plot the orange cumulative curve reaches the dotted 90% line around component 20 out of 64. Blue bars show individual shares.'),
}

# Restored math layout for the four numbered equations. Check the printed number at runtime.
EQUATIONS = {
    11: (369,401,'2.2.1','Bayes theorem','P(H | E) = P(E | H) × P(H) / P(E), where H is the hypothesis and E is the evidence.'),
    13: (137,155,'2.3.1','Gradient descent','new weights = old weights − learning rate × gradient'),
    15: (427,446,'3.1.1','Linear model','predicted value = intercept + weight × feature'),
    20: (430,461,'4.1.1','Sigmoid','sigmoid(z) = 1 / (1 + exp(−z))'),
}
