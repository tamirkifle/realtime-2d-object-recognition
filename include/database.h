/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Object database management for storing and retrieving
 * labeled feature vectors. Uses CSV format for human-readable storage.
 */

 #ifndef DATABASE_H
 #define DATABASE_H
 
 #include <string>
 #include <vector>
 #include "features.h"
 
 struct LabeledFeature {
   std::string label;
   FeatureVector features;
 };
 
 /**
  * Writes a single labeled feature vector to CSV file (append mode)
  * @param filename Path to CSV database file
  * @param label Object label/name
  * @param features Feature vector to save
  * @return 0 on success, -1 on error
  */
 int writeFeatureToDatabase(const std::string &filename, const std::string &label,
                            const FeatureVector &features);
 
 /**
  * Reads all labeled feature vectors from CSV file
  * @param filename Path to CSV database file
  * @param database Output vector of labeled features
  * @return Number of entries read, -1 on error
  */
 int readDatabase(const std::string &filename, std::vector<LabeledFeature> &database);
 
 /**
  * Prints database contents to console
  * @param database Vector of labeled features
  * @return 0 on success
  */
 int printDatabase(const std::vector<LabeledFeature> &database);
 
 /**
  * Gets user input for object label via GUI dialog
  * @return Label string entered by user
  */
 std::string promptForLabelGUI();
 
 /**
  * Gets user input for object label via console
  * @return Label string entered by user
  */
 std::string promptForLabel();
 
 /**
  * Checks if database file exists
  * @param filename Path to database file
  * @return true if file exists
  */
 bool databaseExists(const std::string &filename);
 
 /**
  * Creates database file with header row
  * @param filename Path to database file
  * @return 0 on success, -1 on error
  */
 int createDatabase(const std::string &filename);
 
 #endif