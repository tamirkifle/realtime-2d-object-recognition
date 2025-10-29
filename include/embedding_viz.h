/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: 2D visualization of eigenspace embeddings using PCA projection.
 */

 #ifndef EMBEDDING_VIZ_H
 #define EMBEDDING_VIZ_H
 
 #include <opencv2/opencv.hpp>
 #include <vector>
 #include <string>
 #include "eigenspace.h"
 
 /**
  * Displays 2D visualization of embeddings using PCA projection
  * @param embeddings Vector of labeled embeddings
  * @param window_name Name for visualization window
  * @return 0 on success
  */
 int visualizeEmbeddings2D(const std::vector<EmbeddingFeature> &embeddings,
                           const std::string &window_name = "Embedding Space Visualization");
 
 #endif