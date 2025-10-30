/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: 2D visualization of eigenspace embeddings using PCA projection.
 * Reduces high-dimensional eigenspace embeddings to 2D for visual analysis
 * of cluster separation and training data distribution. Useful for debugging
 * classification performance and understanding feature space structure.
 */

 #ifndef EMBEDDING_VIZ_H
 #define EMBEDDING_VIZ_H
 
 #include <opencv2/opencv.hpp>
 #include <vector>
 #include <string>
 #include "eigenspace.h"
 
 /**
  * Displays 2D visualization of eigenspace embeddings.
  * Uses PCA to project high-dimensional embeddings (typically 20D) down
  * to 2D for visualization. Each object class is assigned a distinct color.
  * Plot shows distribution of training samples in reduced space.
  * 
  * Features:
  * - Color-coded by object label
  * - Axes labeled with principal components
  * - Legend showing label-color mapping
  * - Press 'S' to save screenshot
  * 
  * @param embeddings Vector of labeled embeddings to visualize
  * @param window_name Name for visualization window
  * @return 0 on success, -1 if insufficient data
  */
 int visualizeEmbeddings2D(const std::vector<EmbeddingFeature> &embeddings,
                           const std::string &window_name = "Embedding Space Visualization");
 
 #endif