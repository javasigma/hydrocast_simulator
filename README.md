**ARTIFICIAL INTELLIGENCE**

PROJECT REPORT

**Hydrocast**

Interactive Rainfall-Runoff Flood Simulation via Hybrid AI Algorithms

| **Student ID** | **Name**                | **Class**    | **Professor** | **Score** |
| -------------- | ----------------------- | ------------ | ------------- | --------- |
| **20231141**   | **IGUIDI MOHAMED REDA** | 2023计算机L2 | 朱文杰        |           |
| ---            | ---                     | ---          | ---           | ---       |

**Agenda**

| **1** | **Abstract**                          | A hybrid Random Forest + cellular-automaton flood simulator, in brief                                                                    |
| ----- | ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| **2** | **Key words**                         | Five core concepts: GeoAI, Random Forest, Cellular Automata, D8 routing, interactive simulation                                          |
| **3** | **Introduction & Objective**          | Why thresholds and black-box models fall short; the three project objectives                                                             |
| **4** | **Method**                            | 4.1 Terrain · 4.2 Features · 4.3 Random Forest · 4.4 D8 & border drain · 4.5 Infiltration · 4.6 Cellular automaton · 4.7 Basins & tuning |
| **5** | **Experiment results and Discussion** | 5.1 Running interface · 5.2 Classification · 5.3 Hydrology · 5.4 Problems & Solutions · 5.5 Limitations                                  |
| **6** | **Conclusion**                        | What the hybrid approach achieved and where it goes next                                                                                 |
| **7** | **Reference**                         | Six academic sources                                                                                                                     |
| **8** | **Source code**                       | Package layout, executable and submission note                                                                                           |

# **1\. Abstract**

Flood simulation in conventional geographic information systems relies either on hand-tuned empirical thresholds or on large, pre-trained deep networks whose internal reasoning cannot be inspected and whose outputs are not guaranteed to respect conservation laws. This report presents Hydrocast, a lightweight rainfall-runoff simulator that combines a classical machine-learning classifier with a deterministic physics engine, and in which no pre-trained weights or foundation models are used at any stage. A spectral fractal Brownian motion generator produces synthetic terrain. Six physically scaled features (elevation, slope, Laplacian curvature, aspect as sine and cosine, and detrended roughness) are extracted from the elevation model, and a Random Forest assigns every cell to a land-cover class. Each class carries its own Manning roughness coefficient and soil-moisture capacity, which feed a D8 steepest-descent routing scheme and a cellular automaton that moves water between cells with an explicit scatter-add operation, so that mass is conserved by construction.

To satisfy the course requirement for an AI game or puzzle, the system is framed as an interactive spatial strategy puzzle: terrain, land cover and physical conservation form the rules, and the player changes the rainfall intensity and watches the solver reveal where water gathers. A desktop interface lets the user vary rainfall from 1 to 200 mm/hr, run single storms or a 10/40/100 mm/hr comparison, and replay the cellular-automaton evolution frame by frame. On a 192×192 map the forest reaches 98.3% hold-out accuracy but only 0.62 macro F1, because the water and urban classes are very rare; the simulation conserves rainfall to within the precision readable from the result charts, and runoff scales almost linearly with storm intensity because the soil stores saturate within the first minutes.

# **2\. Key words (3~5)**

| **GeoAI**                  | Applying artificial-intelligence methods to geographic and terrain data; here, classifying land cover from morphology and feeding it to a physical model.  |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Random Forest**          | An ensemble of 120 decision trees (depth 14, balanced class weights) that learns land cover from six terrain features, with no pre-trained weights.        |
| **Cellular Automata**      | A grid model in which each cell updates by local rules; here it moves water between neighbouring cells under Manning friction and infiltration.            |
| **D8 flow routing**        | Each cell drains to its steepest-descent neighbour among eight; a border-drain override stops water from piling up at the map edge.                        |
| **Interactive simulation** | A desktop GUI that frames flood routing as a spatial strategy puzzle: change the rainfall, observe the result, compare scenarios and replay the animation. |

# **3\. Introduction & Objective**

Predicting where rainwater will travel and accumulate is a core problem in hydrology, urban planning and disaster management. In practice, geographic information systems approach it in two loosely coupled steps. First, land cover is estimated, often by thresholding a single index such as NDVI or elevation. Second, runoff is computed from a static lookup table that maps each land-cover class to a fixed runoff coefficient. Both steps have well-known weaknesses. A single-variable threshold cannot express relationships that are inherently multivariate and non-linear: a flat, low-lying, concave patch is probably water or wetland, whereas a flat but elevated patch is more likely to be developed land. Static lookup tables ignore the fact that infiltration changes during a storm as soil approaches saturation, and they say nothing about how water actually moves across the surface.

Deep learning has been proposed as a remedy, and convolutional and recurrent networks have achieved impressive results in remote-sensing classification and in data-driven flood forecasting. Nevertheless, their use in hydrology raises two concerns. The first is interpretability: a network that outputs a flood map does not explain why a given cell is inundated, which makes the result hard to audit. The second is physical consistency: unless conservation constraints are built into the architecture or the loss function, a trained network can create or destroy water, and its behaviour outside the training distribution is unpredictable. Large pre-trained models also add deployment weight that is unnecessary for a teaching-scale application.

Hydrocast takes a different route, which can be described as neuro-symbolic in a loose sense: a statistical learner performs perception (what is on the ground), and a symbolic, rule-based physical engine performs reasoning and simulation (where the water goes). The problem is also naturally expressed as a puzzle. Given a terrain, a land-cover map and a rainfall input, the water must be routed so that every drop follows the steepest permitted descent, is slowed by friction appropriate to the surface, and is neither created nor destroyed. This is a constraint-satisfaction problem in the same family as classic grid puzzles, and it becomes a game when the user can change the input and immediately see the consequences. The project therefore has three objectives:

1. Build the whole system from first principles, with no pre-trained weights or foundation models. Every learned component is trained from scratch on data generated within the program, and every physical component is implemented directly from its governing equation.
2. Provide an interactive, game-like visualisation of flood dynamics, in which the player manipulates the rainfall intensity and observes inundation, comparison between scenarios and frame-by-frame replay.
3. Guarantee strict physical mass conservation, so that the water entering the domain as rainfall equals infiltrated water plus surface water plus water that leaves through the boundary, and verify it with quantitative checks.

# **4\. Method**

The system is organised as a perception-decision-simulation pipeline: terrain generation, feature extraction, land-cover classification, flow-direction computation, and finally time-stepped water routing. The code is divided into corresponding packages (terrain, ai_engine, physics_engine, core and ui). The subsections below describe each algorithm and the reasoning behind it, and the key source code is shown next to the algorithm it implements.

## **4.1 Terrain generation by spectral fractal Brownian motion**

Because the project does not depend on external data, terrain is synthesised. Natural landscapes are approximately statistically self-similar, and their elevation power spectrum follows a power law. Hydrocast reproduces this with spectral synthesis: a field of white Gaussian noise is transformed with the fast Fourier transform, each coefficient is scaled by a frequency-dependent amplitude, and the result is transformed back. For a power spectrum proportional to 1/f^β the amplitude filter is:

_A(k) = |k|^(−β/2), z(x, y) = Re{ IFFT\[ A(k) · FFT(w) \] }_

where w is the white-noise field, k is the radial spatial frequency and β controls roughness. Small β yields rugged, noisy surfaces dominated by high frequencies, whereas large β yields smooth, rolling relief. The zero-frequency term is suppressed to avoid a divide-by-zero. The real part of the inverse transform is min-max normalised and scaled to a chosen elevation range in metres, with the horizontal cell size set by a resolution parameter (30 m by default). An optional ridged multifractal transform, (1 − |n|)^s, can sharpen crest lines. The two parameters β and elevation range are exposed to the user and, through the keyword parser of Section 4.7, can be set from phrases such as "flat coastal valley". The generator follows the fractional Brownian motion model of Mandelbrot and Van Ness \[5\].

## **4.2 Feature extraction**

The classifier receives six features per cell: elevation, slope, Laplacian curvature, the sine and cosine of aspect, and detrended roughness. Slope, curvature and roughness are physically scaled with the true cell spacing, so they describe the local shape of the surface independently of the arbitrary vertical range of a generated map. Elevation itself is included but, as Section 5.2 shows, it carries very little weight in the trained model. Aspect is encoded as sine and cosine so that the circular quantity has no artificial discontinuity at 0°/360°.

**Slope.** With elevation z on a grid of spacing Δ metres, the partial derivatives are estimated with central differences, which are second-order accurate and unbiased with respect to direction:

_∂z/∂x ≈ (z\[i, j+1\] − z\[i, j−1\]) / (2Δ), ∂z/∂y ≈ (z\[i+1, j\] − z\[i−1, j\]) / (2Δ)_

_S = √\[ (∂z/∂x)² + (∂z/∂y)² \] (m/m), aspect = atan2(∂z/∂y, ∂z/∂x)_

Slope is expressed as rise over run (m/m) rather than degrees, because Manning's equation in Section 4.6 uses it in that form. Dividing by the true cell spacing is essential: without it, the same landscape would yield different slopes at different grid resolutions.

**Laplacian curvature.** The second derivative of elevation measures whether the surface is locally bowl-shaped or dome-shaped. In the implementation it is obtained by differentiating the gradient fields a second time:

_κ = ∂²z/∂x² + ∂²z/∂y² (1/m); κ > 0: valley / depression, κ < 0: ridge_

A positive value means the centre cell lies below the average of its neighbours, i.e. a concavity such as a valley floor where water converges, and a negative value means a convex ridge where water diverges. Slope alone cannot make this distinction, because a ridge and a valley can have identical gradient magnitudes on their flanks.

**Detrended local roughness.** Roughness is the local variability of elevation after the large-scale trend has been removed. A local mean of the DEM is computed with a 5×5 uniform window, subtracted from the DEM to obtain a residual, and the root-mean-square of the residual over the same window is taken:

_r = z − mean₅ₓ₅(z), σ = √( mean₅ₓ₅( r² ) )_

Detrending matters because a uniform steep hillside has a large elevation range inside any window but is geometrically smooth; the residual removes that planar component so that only genuine surface texture remains. The six feature layers are stacked into an H×W×6 array and flattened into an (H·W)×6 matrix, so that each cell becomes one training sample.

| **CODE SNIPPET 1 · Physically scaled feature engineering** src/hydrocast/ai_engine/feature_extractor.py                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `def extract_features(elevation_m, resolution_m=30.0):`<br>`dem = elevation_m.astype(np.float64, copy=False)`<br>`gy, gx = np.gradient(dem, resolution_m) # central-difference`<br>`slope = np.hypot(gx, gy) # m/m`<br>`aspect = np.arctan2(gy, gx)`<br>`d2y = np.gradient(gy, resolution_m, axis=0) # Laplacian curvature`<br>`d2x = np.gradient(gx, resolution_m, axis=1)`<br>`curvature = d2x + d2y # + valley, - ridge`<br>`win = 5`<br>`local_mean = ndimage.uniform_filter(dem, size=win, mode="nearest")`<br>`residual = dem - local_mean`<br>`roughness = np.sqrt(ndimage.uniform_filter(residual**2, size=win))`<br>`stack = np.stack([dem, slope, curvature,`<br>`np.sin(aspect), np.cos(aspect), roughness], axis=-1)`<br>`return FeatureStack(matrix=stack.reshape(-1, 6), shape=dem.shape, names=FEATURE_NAMES)` |

## **4.3 Land-cover classification with a Random Forest**

**Ground truth.** Hydrocast has no labelled satellite imagery, so labels are generated from morphological rules, and the classifier learns to recover them from the feature stack. The important design decision is that the rules are not simple elevation thresholds. Slope and roughness are first converted to \[0, 1\] by percentile normalisation (division by their 99th percentile, with clipping), which makes the rules independent of map scale. Water is then assigned to low, concave and flat cells; bare soil to steep, convex cells; and the remaining flat, low-roughness cells form a candidate mask for urban land.

A raw flat mask is speckled with isolated pixels, because fractal terrain contains very few genuinely flat areas, and using it directly would produce salt-and-pepper urban labels that a classifier could only memorise as pixel noise. A binary morphological opening with a 5×5 structuring element (erosion followed by dilation) therefore removes thin or isolated structures and keeps only compact blobs. Connected-component labelling identifies each blob, a size filter keeps the largest ones, and these become the urban class. Cells not assigned to another class default to forest. Finally, about 2% of labels are randomly reassigned (class jitter), which prevents the problem from being perfectly separable and emulates the uncertainty of real land-cover labels. Quantile-based thresholds are used so that each generated map contains some cells of every class.

**Classifier.** A Random Forest \[1\] is used because it handles non-linear interactions between features, needs no feature scaling, is inexpensive to train and provides feature-importance scores. The forest is an ensemble of decision trees, each fitted on a bootstrap sample and restricted at each split to a random subset of features. Each split minimises the Gini impurity of the child nodes:

_G = 1 − Σₖ pₖ²_

where pₖ is the fraction of samples of class k in the node. The ensemble prediction is the majority vote across trees, which reduces the variance of any single tree. The configuration is 120 trees with a maximum depth of 14. The data are divided by stratified sampling with a 20% hold-out so that the rare classes appear in both sets in the same proportion as in the full map, and class_weight is set to "balanced" so that minority classes are weighted inversely to their frequency. Evaluation uses hold-out accuracy together with per-class precision, recall and F1; the macro-averaged F1 is the headline measure because plain accuracy is dominated by the majority classes. After training, the forest predicts a class for every pixel, yielding the land-cover map passed to the physics engine.

| **CODE SNIPPET 2 · Random Forest classification** src/hydrocast/ai_engine/map_classifier.py                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `def train_and_predict(features, ground_truth, *, seed=42, test_size=0.2,`<br>`n_estimators=120, max_depth=14):`<br>`X, y = features.matrix, ground_truth.ravel()`<br>`X_tr, X_te, y_tr, y_te = train_test_split(`<br>`X, y, test_size=test_size, random_state=seed, stratify=y)`<br>`rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,`<br>`random_state=seed, n_jobs=-1, class_weight="balanced")`<br>`rf.fit(X_tr, y_tr)`<br>`acc = float(rf.score(X_te, y_te))`<br>`raster = rf.predict(X).reshape(features.shape).astype(np.int32)`<br>`importances = dict(zip(features.names, rf.feature_importances_.tolist()))`<br>`return ClassificationResult(raster=raster, feature_importances=importances,`<br>`accuracy_holdout=acc)` |

## **4.4 D8 flow routing and the border-drain override**

Water on a surface follows gravity, and the D8 algorithm \[2\] discretises this by letting each cell drain to exactly one of its eight neighbours, namely the one with the steepest downhill gradient. For a cell c and neighbour k at distance dₖ (Δ for the four edge neighbours, √2·Δ for the four diagonals):

_gₖ = (z꜀ − zₖ) / dₖ, direction(c) = argmaxₖ gₖ subject to gₖ > 0_

The result is a direction code from 0 to 7 for each cell. Dividing by the true distance prevents a systematic bias toward diagonals, which would otherwise appear to have larger drops. If no neighbour is lower, the cell is a pit and is flagged as such; in the cellular automaton, pits retain their water, which is how lakes and depressions fill. From the direction codes, a flat-index receiver table is built so that each cell holds the index of the cell it drains to, or −1 when it has none inside the domain.

**The border-drain override.** A pure D8 scheme has a subtle defect at the edges of a finite map. A border cell whose steepest neighbour lies inside the map routes water inward, and a border cell that is a local minimum in the clipped neighbourhood becomes a pit. Water arriving from upslope therefore piles up along the boundary, as if the map were enclosed by an invisible wall, producing an artificial dam that has no counterpart in a real landscape. The remedy is to override the direction of every cell on the four edges so that it points off the map (row 0 drains upward, the last row downward, and similarly for the first and last columns). Border cells are then outlets rather than pits, water that reaches the boundary leaves the system, and the outflow is recorded so that it appears in the mass balance. The consequences are described in Section 5.4.

## **4.5 Surface properties and the saturating infiltration model**

Each land-cover class is mapped through a lookup table to a Manning roughness coefficient n and to a soil-moisture capacity, with orders of magnitude following standard hydrology tables \[4\]: urban pavement is smooth (low n) and has almost no storage, forest has high roughness and a deep absorbing layer, bare soil lies between the two, and water bodies have low roughness and are effectively saturated. The class map is thereby converted into two raster layers, n(x, y) and capacity(x, y), plus a mutable soil-moisture store M(x, y) initialised to zero.

Rainfall is not turned into runoff by a fixed coefficient. At each time step of length Δt the rainfall depth P = I·Δt (with intensity I in mm/hr) is applied to every cell. The cell first fills its soil-moisture store, and only the excess becomes surface runoff:

_f = min( P, C − M ), M ← M + f, R = P − f_

Here C is the cell capacity, f the infiltrated depth and R the runoff depth added to the surface water. This saturating behaviour reproduces a real phenomenon: early in a storm the soil absorbs almost everything, but once its store is full it sheds nearly all further rain. Because f + R = P by construction, the rainfall budget closes exactly at this stage.

## **4.6 Cellular automaton and Manning-based, mass-conserving routing**

Surface water is represented by a depth raster h (in mm). At every step the automaton executes four operations.

1. Rainfall application. The runoff depth R from Section 4.5 is added to the surface depth, h ← h + R.
2. Velocity. Manning's equation gives v = (1/n)·R_h^(2/3)·√S. In this simplified implementation the hydraulic-radius term is neglected, so v = (1/n)·√S in m/s with S the local slope in m/m. Rough surfaces (large n) and gentle slopes both produce slow flow.
3. Travel fraction. The fraction of a cell's water that leaves in one step is the distance travelled divided by the distance to the receiver, f_t = clip( v·Δt / d, 0, 1 ), with d = Δ for orthogonal moves and √2·Δ for diagonal moves. The clip at 1 guarantees that a cell can never export more water than it holds.
4. Routing. The moved depth is m = h·f_t. Pit cells keep their water; every moving cell sends m to its receiver.

The critical implementation detail is the last step. A naive vectorised update such as new\[receiver\] += m is wrong in NumPy: when several source cells share the same receiver (exactly what happens in a convergent valley) the fancy-indexed assignment applies only one of the contributions, so water silently disappears. Hydrocast therefore uses the unbuffered scatter-add np.add.at(new_flat, receiver, m), which accumulates every contribution including duplicates:

_h′ = h − m + ScatterAdd(receiver, m), off-map receivers recorded as outflow_

Since the quantity subtracted from the sources equals the quantity added to the receivers or recorded as boundary outflow, the total volume of water is conserved to floating-point precision. Snapshots of the depth raster are stored at an adaptive interval so that the GUI can replay the evolution without storing every step. Per-run outputs are the peak depth, total runoff, total infiltration, hydrograph time series and flood-extent fraction. The cellular-automaton approach to flood modelling follows the tradition described by Dottori and Todini \[3\].

## **4.7 Basin detection, text parsing and parameter tuning**

Several smaller modules make the puzzle interactive. A keyword parser uses regular expressions to map phrases such as "heavy storm" to a rainfall intensity and duration, to override them with explicit numbers such as "40 mm/hr", and to translate terrain words into generator parameters. A grounding module converts region phrases (valley, ridge) into spatial masks using quantile thresholds on elevation and saddle detection.

**Spectral basin detection.** The D8 graph is converted to an undirected sparse adjacency matrix A, a normalised graph Laplacian is formed, its k smallest eigenvectors give a spectral embedding of the cells, and k-means clustering on that embedding delineates drainage basins. Cells that drain to the same outlet are strongly connected in the graph, so they fall into the same cluster.

_L = D^(−1/2) (I − A) D^(−1/2), \[v₁ … v_k\] = eigsh(L, k, "SM"), labels = KMeans(v)_

| **CODE SNIPPET 3 · Spectral clustering for basin detection** src/hydrocast/ai_engine/topology.py                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `def detect_basins(d8, *, n_basins=8, seed=0):`<br>`A = _d8_adjacency(d8) # undirected sparse graph`<br>`n = A.shape[0]`<br>`deg = np.asarray(A.sum(axis=1)).ravel()`<br>`D_inv = 1.0 / np.sqrt(np.maximum(deg, 1.0))`<br>`Dm = coo_matrix((D_inv, (np.arange(n), np.arange(n)))).tocsr()`<br>`L = Dm @ (coo_matrix(np.eye(n)) - A) @ Dm # Normalized Laplacian`<br>`_, vecs = eigsh(L, k=n_basins, which="SM") # Top-k eigenvectors`<br>`kmeans = KMeans(n_clusters=n_basins, random_state=seed, n_init=10).fit(vecs)`<br>`labels = kmeans.labels_.reshape(d8.shape).astype(np.int32) + 1`<br>`return TopologyResult(basin_labels=labels, n_basins=n_basins, ...)` |

**Random-search tuning.** To generate maps with a desired steepness, a random-search optimiser samples the fractal exponent β from \[2.2, 3.0\] and the elevation range from \[300, 1200\] m, generates a terrain for each of 12 trials, and keeps the candidate whose mean slope is closest to a target (default 10°). The objective is the negative L1 distance to the target, and the best candidate is updated by arg-max:

_score = −| slope − slope_target |, best = argmax over trials of score_

| **CODE SNIPPET 4 · Random-search hyper-parameter tuning** src/hydrocast/ai_engine/optimizer.py                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `def random_search(target_slope_deg=10.0, *, n_trials=12, seed=0, size=128):`<br>`rng = np.random.default_rng(seed)`<br>`best = None`<br>`for _ in range(n_trials):`<br>`beta = float(rng.uniform(2.2, 3.0))`<br>`rng_m = float(rng.uniform(300.0, 1200.0))`<br>`grid = generate_terrain(size, size, beta=beta, elevation_range_m=rng_m, seed=seed)`<br>`slope = float(np.degrees(np.arctan(grid.slope_deg.mean())))`<br>`score = -abs(slope - target_slope_deg) # L1 objective`<br>`cand = TuneResult(beta=beta, elevation_range_m=rng_m,`<br>`mean_slope_deg=slope, score=score)`<br>`if best is None or cand.score > best.score:`<br>`best = cand`<br>`return best` |

Finally, the GUI caches the built pipeline so that changing the rainfall slider re-runs only the physics, and a scheduler advances the animation every 120 ms.

# **5\. Experiment results and Discussion**

## **5.1 Running interface**

The program runs in two modes. In command-line mode, python main.py --size 192 --seed 3 executes the complete pipeline, prints a log line for each stage and writes comparison charts, hydrographs, a summary panel and an animated GIF to the outputs folder. In GUI mode, python main.py --gui opens the window shown in Figure 1. The toolbar offers a rainfall slider (1 to 200 mm/hr), a Run button for a single storm, a Compare 10/40/100 button that shows a no-rain baseline and three storms side by side with a shared depth colour scale, Play and Stop buttons for the cellular-automaton animation, and Save PNG and Save GIF buttons. A text option, for example --text "heavy storm in a mountainous valley", passes a sentence through the keyword parser. The application is packaged as a Windows executable with PyInstaller.

_Figure 1. The Hydrocast GUI after pressing "Compare 10/40/100": baseline land cover and flood depth at three rainfall intensities._

## **5.2 Classification results**

Figure 2 shows the log printed when the pipeline starts. On the 192×192 map (36,864 cells) the 120-tree forest trained in 634 ms, and the 20% hold-out set contains 7,373 cells. Table 1 gives the per-class results.


| **Class**            | **Precision** | **Recall** | **F1-score**     | **Support (test cells)** |
| -------------------- | ------------- | ---------- | ---------------- | ------------------------ |
| Water                | 1.00          | **0.33**   | **0.50**         | 57                       |
| ---                  | ---           | ---        | ---              | ---                      |
| Forest               | 0.98          | 0.99       | 0.99             | 3,972                    |
| ---                  | ---           | ---        | ---              | ---                      |
| Bare soil            | 0.99          | 0.99       | 0.99             | 3,302                    |
| ---                  | ---           | ---        | ---              | ---                      |
| Urban                | **0.00**      | **0.00**   | **0.00**         | 42                       |
| ---                  | ---           | ---        | ---              | ---                      |
| **Accuracy**         |               |            | **0.98 (0.983)** | 7,373                    |
| ---                  | ---           | ---        | ---              | ---                      |
| **Macro average**    | 0.74          | 0.58       | **0.62**         | 7,373                    |
| ---                  | ---           | ---        | ---              | ---                      |
| **Weighted average** | 0.98          | 0.98       | **0.98**         | 7,373                    |
| ---                  | ---           | ---        | ---              | ---                      |

_Table 1. Hold-out classification report (20% stratified split). Weak cells are shaded red._

The overall accuracy of 98.3% is real but misleading on its own. Forest and bare soil make up 98.7% of the test cells and are classified almost perfectly, which dominates accuracy and the weighted average. The macro F1 of 0.62 is the fairer summary: water is predicted with perfect precision but only one third of water cells are found (recall 0.33), and the urban class, with 42 test cells (0.57%), is never predicted correctly. The likely reasons are twofold. First, the classes are tiny, and the 2% label jitter flips roughly 147 of the 7,373 test cells at random, which is more than the number of water and urban cells together (99), so part of the minority labels is irreducible noise. Second, the urban label is produced by a spatial rule (binary opening and a blob-size filter) that a per-pixel classifier looking at five-by-five neighbourhood features cannot fully reproduce. Class balancing was applied, but it was not enough to overcome these two effects.

| **Feature**           | **Importance** | **Relative weight**        |
| --------------------- | -------------- | -------------------------- |
| slope_m_per_m         | **0.686**      | ██████████████████████████ |
| ---                   | ---            | ---                        |
| curvature_1_per_m     | **0.252**      | ██████████                 |
| ---                   | ---            | ---                        |
| detrended_roughness_m | 0.029          | █                          |
| ---                   | ---            | ---                        |
| elevation_m           | 0.016          | ▌                          |
| ---                   | ---            | ---                        |
| aspect_sin            | 0.009          | ▎                          |
| ---                   | ---            | ---                        |
| aspect_cos            | 0.009          | ▎                          |
| ---                   | ---            | ---                        |

_Table 2. Random Forest feature importances (sum = 1)._

Table 2 shows that slope (68.6%) and curvature (25.2%) account for 93.8% of the model's decisions. This is consistent with the labelling rules, which are built mainly from steepness and concavity, and it supports the design choice of physically scaled features: raw elevation carries only 1.6% of the importance, so the classifier is genuinely reading terrain shape and not memorising height. Aspect has almost no influence, as expected, since none of the rules depend on the direction a slope faces.

## **5.3 Hydrological results**

Figures 3 and 4 are produced by the command-line run for storms of 10, 40 and 100 mm/hr on the same terrain, and Table 3 collects the values read from them (marked ≈ where read from a chart). The rainfall totals of 50, 200 and 500 mm correspond to a 5-hour storm.


_Figure 4. Rainfall response: peak depth (left axis) against runoff and infiltration totals (right axis)._

| **Rainfall (mm/hr)** | **Rain total (mm)** | **Peak depth (mm)** | **Runoff (mm)** | **Infiltration (mm)** | **Peak depth in GUI compare (mm)** |
| -------------------- | ------------------- | ------------------- | --------------- | --------------------- | ---------------------------------- |
| 10                   | 50                  | ≈ 50                | ≈ 43            | ≈ 7.5                 | 90.5                               |
| ---                  | ---                 | ---                 | ---             | ---                   | ---                                |
| 40                   | 200                 | ≈ 200               | ≈ 192           | ≈ 7.5                 | 390.5                              |
| ---                  | ---                 | ---                 | ---             | ---                   | ---                                |
| 100                  | 500                 | ≈ 500               | ≈ 492           | ≈ 7.5                 | 990.5                              |
| ---                  | ---                 | ---                 | ---             | ---                   | ---                                |

_Table 3. Simulation results for three rainfall intensities._ **\[Optional: replace ≈ values with the exact \[mass\] / \[summ\] log lines\]**

Three observations follow. First, runoff plus infiltration is approximately equal to the rain total in every case (≈ 50.5, 199.5 and 499.5 mm against 50, 200 and 500 mm), so the water budget closes to within the precision of the charts, which supports the conservation objective. Second, cumulative infiltration is the same ≈ 7.5 mm at all three intensities. This is the signature of the saturating store: the soil capacity is fixed, so a light storm and a violent storm both fill it within the first minutes, and every further millimetre becomes runoff. As a consequence the runoff fraction rises from about 86% at 10 mm/hr to 96% at 40 mm/hr and 98% at 100 mm/hr, and net surface volume grows almost linearly with intensity. Third, peak depth also grows linearly and, in the command-line run, is approximately equal to the total rain depth. This suggests that the deepest cells are ponds or pits that retain all the water they receive, rather than cells in the middle of fast-draining channels.

The peaks in the GUI comparison (Figure 1) are 90.5, 390.5 and 990.5 mm, i.e. exactly 100, 400 and 1,000 mm minus 9.5 mm, which is consistent with a storm window twice as long as the command-line run. **\[Confirm the GUI storm duration in config.yaml\]**. The qualitative picture in Figure 1 matches the physics: at 10 mm/hr the water is a thin, scattered film, and as intensity rises the film thickens and the valley network turns progressively darker blue, while the baseline panel (no rain) shows the land-cover classes themselves.

## **5.4 Problems encountered and solutions**

| **PROBLEM 1 — The visualisation white-out**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| In the first working version the numbers looked plausible but the pictures were almost blank. The flood-depth raster was drawn over the terrain with Matplotlib's Blues colormap, and the map appeared washed out in white, hiding the hillshade underneath. Inspection of the raw depth array revealed the cause: water that reached the edge of the map could not leave, because the D8 scheme had no outlet there. It accumulated along the boundary, and the peak depth rose above 500 mm while the water in the interior valleys was only about 10–20 mm.<br><br>The rendering step made the problem visible. The colour scale was normalised to the absolute maximum of the depth field, so the 500 mm boundary cells occupied the dark end of the scale and every ordinary depth was mapped to roughly 2–4% of the range, which in the Blues colormap is almost pure white. A meaningful signal (10–20 mm of water in the valleys) was invisible because of one artefact at the borders. The problem therefore had two layers: a physical flaw (artificial damming at the edges) and a presentation flaw (a colour scale that is not robust to outliers). |

| **SOLUTION 1 — Border-drain override + 95th-percentile colour scale**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Part 1 · physics.** The flaw was fixed at its source with the algorithm of Section 4.4: every edge cell now points off the map, so boundary water leaves as recorded outflow. Boundary depths fell to the same range as the interior. The physical fix was applied first, because fixing only the colour scale would have left a physically wrong simulation hidden behind a better-looking picture.<br><br>**Part 2 · visualisation.** Even with correct physics a depth field has a heavy right tail: a few pit cells hold far more water than a typical wet cell (the results in Section 5.3 still contain peaks of 50 to 500 mm). Scaling to the maximum is therefore fragile. The colour limit was changed to the 95th percentile of the water-depth values, with larger values clipped to the darkest blue. A percentile is a robust statistic: up to 5% of extreme cells can be arbitrarily large without moving the scale. The map now shows a graded range of blues in valleys and channels, with terrain relief still visible in the dry cells. The lesson is that numerical and visual correctness must be checked separately, and that the maximum is a poor choice for a colour scale. |

| **PROBLEM 2 — Very low recall for the water and urban classes**                                                                                                                                                                                                                                                          |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| On purely fractal terrain, large flat compact regions are rare, so the first version of the ground truth produced very few water and urban cells. The forest saw too few examples of those classes, and their recall was poor even though overall accuracy looked high, which is the classic symptom of class imbalance. |

| **SOLUTION 2 — Quantile rules, morphological opening, stratification and class weights (partially effective)**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Four measures were taken. The rule thresholds were changed from fixed values to quantiles so that every generated map contains some cells of each class. A morphological opening and size filter (Section 4.3) make the urban class a set of coherent blobs instead of scattered pixels. Stratified splitting guarantees that minority classes are present in both training and test sets, and class_weight="balanced" raises their influence during training. In demonstrations the terrain can also be steered toward more classifiable landforms by lowering β, for example with the phrase "flat coastal valley".<br><br>**Outcome.** These measures give the forest enough examples to find water with perfect precision (recall rose to 0.33), but the urban class is still not recovered (F1 = 0.00, Table 1). The problem is mitigated, not solved, and it is reported as an open limitation below. |

## **5.5 Limitations**

The study has limitations that should be stated plainly. The terrain and the labels are synthetic, so the classification scores do not demonstrate performance on real imagery. The urban class is not recovered and water recall is only 0.33, so the land-cover map contains almost no urban cells and the simulated hydrology is driven mainly by forest and bare-soil parameters. A per-pixel classifier has no access to the spatial context that defines the urban label; adding larger-window features or a post-classification morphological step are obvious improvements. The hydraulic radius is neglected in Manning's equation, and the velocity formulation has no inertia or backwater effects, so the model is a conceptual runoff router rather than a full shallow-water solver. D8 allows a single receiver per cell and cannot represent flow divergence on planar slopes. Finally, the model has not been calibrated against observed flood data. These constraints are acceptable for the educational and interactive purpose of the project, and they define the directions for future work.

# **6\. Conclusion**

This project built Hydrocast, an interactive flood-simulation system in which a Random Forest classifier and a physics-based cellular automaton cooperate without any pre-trained model. The classifier turns six terrain features into a land-cover map (98.3% hold-out accuracy, dominated by slope and curvature), the map parameterises friction and infiltration, and a D8-routed, scatter-add cellular automaton moves water in a way that conserves mass by construction: in the experiments, runoff plus infiltration reproduced the applied rainfall, and the saturating soil store produced the expected response of a fixed absorption capacity followed by near-total runoff. Framing the system as a spatial strategy puzzle satisfied the course requirement and made the algorithms observable: the user changes one parameter and sees how terrain, land cover and conservation together determine where the water goes.

The report is equally candid about what did not work. The macro F1 of 0.62 and the zero score for the urban class show that rare, spatially defined classes are hard for a per-pixel learner trained on jittered synthetic labels, and the white-out problem showed that an error in the physics and a weakness in the visualisation can combine to hide a correct result. Fixing both the border drainage and the colour scale was necessary. The same architecture could be applied to real data by replacing the synthetic generator with a digital elevation model such as SRTM and the synthetic labels with a real land-cover product, and extended with a fuller hydraulic formulation. Such a step would move the approach from a teaching tool toward practical GeoAI applications in urban drainage planning and flood-risk communication.

# **7\. Reference**

\[1\] Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.

\[2\] O'Callaghan, J. F., & Mark, D. M. (1984). The extraction of drainage networks from digital elevation data. Computer Vision, Graphics, and Image Processing, 28(3), 323–344.

\[3\] Dottori, F., & Todini, E. (2011). Developments of a flood inundation model based on the cellular automata approach: Testing different methods to improve model performance. Physics and Chemistry of the Earth, Parts A/B/C, 36(7–8), 266–280.

\[4\] Chow, V. T., Maidment, D. R., & Mays, L. W. (1988). Applied Hydrology. McGraw-Hill.

\[5\] Mandelbrot, B. B., & Van Ness, J. W. (1968). Fractional Brownian motions, fractional noises and applications. SIAM Review, 10(4), 422–437.

\[6\] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.

# **8\. Source code**

The key algorithms are shown in Code Snippets 1–4 in Section 4 (feature extraction, Random Forest classification, spectral basin detection and random-search tuning). The complete Python source code of the project and the compiled Windows executable generated with PyInstaller are submitted as separate attachments, electronically and in print, in accordance with the project guidelines. The package layout is:

| **Module**      | **Contents**                                                                                  |
| --------------- | --------------------------------------------------------------------------------------------- |
| terrain/        | map_generator.py (spectral fBm), loader.py                                                    |
| ---             | ---                                                                                           |
| ai_engine/      | feature_extractor.py, map_classifier.py, topology.py, grounding.py, optimizer.py              |
| ---             | ---                                                                                           |
| physics_engine/ | d8_flow.py, manning_friction.py, cellular_automata.py                                         |
| ---             | ---                                                                                           |
| core/           | log.py, metrics.py, schemas.py, text_parser.py                                                |
| ---             | ---                                                                                           |
| ui/             | gui_app.py (interactive window), charts.py (figures and GIF)                                  |
| ---             | ---                                                                                           |
| main.py, tests/ | command-line / GUI entry point; unit tests for features, flow simulation, parser and topology |
| ---             | ---                                                                                           |
