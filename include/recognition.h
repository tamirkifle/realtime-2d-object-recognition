/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Object recognition using nearest-neighbor classification
 * with scaled Euclidean distance metric. Provides translation, scale,
 * and rotation invariant recognition by normalizing feature distances
 * using standard deviations across the training database.
 */

 #ifndef RECOGNITION_H
 #define RECOGNITION_H
 
 #include <string>
 #include <vector>
 #include "features.h"
 #include "database.h"
 
 /**
  * Structure containing classification result information.
  */
 struct ClassificationResult {
   std::string label;      // Predicted object label
   double distance;        // Scaled Euclidean distance to nearest neighbor
   double confidence;      // Confidence score (0.0 to 1.0)
 };
 
 /**
  * Computes standard deviation for each feature across database.
  * Used to normalize feature distances and give equal weight to all features.
  * Features with high variance get scaled down, low variance scaled up.
  * 
  * @param database Vector of labeled features
  * @param std_devs Output vector of 7 standard deviations (one per feature)
  * @return 0 on success, -1 if database empty
  */
 int computeStandardDeviations(const std::vector<LabeledFeature> &database,
                                std::vector<double> &std_devs);
 
 /**
  * Computes scaled Euclidean distance between two feature vectors.
  * Formula: sqrt(sum(((f1[i] - f2[i]) / stdev[i])^2))
  * This normalization makes all features contribute equally to distance.
  * 
  * @param f1 First feature vector
  * @param f2 Second feature vector
  * @param std_devs Standard deviations for each feature (for scaling)
  * @return Scaled Euclidean distance
  */
 double computeScaledEuclideanDistance(const FeatureVector &f1,
                                       const FeatureVector &f2,
                                       const std::vector<double> &std_devs);
 
 /**
  * Classifies unknown feature vector using nearest-neighbor.
  * Finds training sample with minimum scaled Euclidean distance.
  * Returns label of closest match.
  * 
  * @param unknown Unknown feature vector to classify
  * @param database Vector of labeled training features
  * @param std_devs Standard deviations for scaling distances
  * @param result Output classification result
  * @return 0 on success, -1 if database empty
  */
 int classifyNearestNeighbor(const FeatureVector &unknown,
                             const std::vector<LabeledFeature> &database,
                             const std::vector<double> &std_devs,
                             ClassificationResult &result);
 
 /**
  * Determines if object should be classified as unknown.
  * Uses distance threshold to reject objects too far from any training sample.
  * Prevents false positives on novel objects.
  * 
  * @param distance Scaled Euclidean distance to nearest neighbor
  * @param threshold Maximum distance to consider a match (default 3.0)
  * @return true if object should be classified as unknown
  */
 bool isUnknownObject(double distance, double threshold = 3.0);
 
 /**
  * Computes confidence score from distance (0.0 to 1.0).
  * Uses exponential decay: confidence = exp(-distance).
  * Closer matches get higher confidence.
  * 
  * @param distance Scaled Euclidean distance
  * @return Confidence value (1.0 = perfect match, 0.0 = very different)
  */
 double computeConfidence(double distance);
 
 /**
  * Finds K nearest neighbors to unknown object.
  * Returns K closest training samples sorted by distance.
  * Useful for k-NN classification or confidence estimation.
  * 
  * @param unknown Unknown feature vector
  * @param database Vector of labeled training features
  * @param std_devs Standard deviations for scaling distances
  * @param K Number of neighbors to find
  * @param results Output vector of K nearest neighbors
  * @return 0 on success, -1 if database empty
  */
 int findKNearestNeighbors(const FeatureVector &unknown,
                           const std::vector<LabeledFeature> &database,
                           const std::vector<double> &std_devs,
                           int K,
                           std::vector<ClassificationResult> &results);
 
 #endif