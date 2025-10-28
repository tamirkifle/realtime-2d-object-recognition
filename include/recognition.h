/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Object recognition using nearest-neighbor classification
 * with scaled Euclidean distance metric for translation, scale, and
 * rotation invariant recognition.
 */

 #ifndef RECOGNITION_H
 #define RECOGNITION_H
 
 #include <string>
 #include <vector>
 #include "features.h"
 #include "database.h"
 
 struct ClassificationResult {
   std::string label;
   double distance;
   double confidence;
 };
 
 /**
  * Computes standard deviation for each feature across database
  * @param database Vector of labeled features
  * @param std_devs Output vector of 7 standard deviations
  * @return 0 on success
  */
 int computeStandardDeviations(const std::vector<LabeledFeature> &database,
                                std::vector<double> &std_devs);
 
 /**
  * Computes scaled Euclidean distance between two feature vectors
  * Uses formula: sqrt(sum(((f1[i] - f2[i]) / stdev[i])^2))
  * @param f1 First feature vector
  * @param f2 Second feature vector
  * @param std_devs Standard deviations for scaling
  * @return Scaled Euclidean distance
  */
 double computeScaledEuclideanDistance(const FeatureVector &f1,
                                       const FeatureVector &f2,
                                       const std::vector<double> &std_devs);
 
 /**
  * Classifies unknown feature vector using nearest-neighbor
  * @param unknown Unknown feature vector to classify
  * @param database Vector of labeled training features
  * @param std_devs Standard deviations for scaling
  * @param result Output classification result
  * @return 0 on success, -1 if database empty
  */
 int classifyNearestNeighbor(const FeatureVector &unknown,
                             const std::vector<LabeledFeature> &database,
                             const std::vector<double> &std_devs,
                             ClassificationResult &result);
 
 /**
  * Determines if object is unknown (distance too large)
  * @param distance Scaled Euclidean distance to nearest neighbor
  * @param threshold Maximum distance to consider a match (default 3.0)
  * @return true if object should be classified as unknown
  */
 bool isUnknownObject(double distance, double threshold = 3.0);
 
 /**
  * Computes confidence score from distance (0.0 to 1.0)
  * @param distance Scaled Euclidean distance
  * @return Confidence value (1.0 = perfect match, 0.0 = very different)
  */
 double computeConfidence(double distance);
 
 /**
  * Finds K nearest neighbors
  * @param unknown Unknown feature vector
  * @param database Vector of labeled training features
  * @param std_devs Standard deviations for scaling
  * @param K Number of neighbors to find
  * @param results Output vector of K nearest neighbors
  * @return 0 on success
  */
 int findKNearestNeighbors(const FeatureVector &unknown,
                           const std::vector<LabeledFeature> &database,
                           const std::vector<double> &std_devs,
                           int K,
                           std::vector<ClassificationResult> &results);
 
 #endif