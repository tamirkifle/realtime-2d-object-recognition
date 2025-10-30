/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Object database management for storing and retrieving
 * labeled feature vectors. Uses CSV format for human-readable storage
 * and easy inspection. Provides full CRUD operations for training data.
 */

 #ifndef DATABASE_H
 #define DATABASE_H
 
 #include <string>
 #include <vector>
 #include <map>
 #include "features.h"
 
 /**
  * Structure pairing an object label with its feature vector.
  * Represents a single training sample in the database.
  */
 struct LabeledFeature {
   std::string label;       // Object class name
   FeatureVector features;  // 7-element feature vector
   int index;               // Row index in database file
 };
 
 /**
  * Writes single labeled feature vector to CSV database.
  * Appends new entry to end of file. Creates file if it doesn't exist.
  * 
  * @param filename Path to CSV database file
  * @param label Object class name
  * @param features 7-element feature vector to save
  * @return 0 on success, -1 on file error
  */
 int writeFeatureToDatabase(const std::string &filename, const std::string &label,
                            const FeatureVector &features);
 
 /**
  * Reads all labeled feature vectors from CSV database.
  * Loads entire database into memory for classification operations.
  * 
  * @param filename Path to CSV database file
  * @param database Output vector of labeled features
  * @return Number of entries read, -1 on file error
  */
 int readDatabase(const std::string &filename, std::vector<LabeledFeature> &database);
 
 /**
  * Prints database contents to console.
  * Displays all entries with feature values for debugging.
  * 
  * @param database Vector of labeled features to print
  * @return 0 on success
  */
 int printDatabase(const std::vector<LabeledFeature> &database);
 
 /**
  * Checks if database file exists.
  * Used to determine if database needs initialization.
  * 
  * @param filename Path to database file
  * @return true if file exists and is readable
  */
 bool databaseExists(const std::string &filename);
 
 /**
  * Creates new database file with CSV header row.
  * Initializes empty database with column names.
  * 
  * @param filename Path to database file
  * @return 0 on success, -1 on file error
  */
 int createDatabase(const std::string &filename);
 
 /**
  * Computes sample counts per label.
  * Used for database statistics and GUI display.
  * 
  * @param database Vector of labeled features
  * @param label_counts Output map of label -> sample count
  * @return 0 on success
  */
 int getLabelCounts(const std::vector<LabeledFeature> &database,
                    std::map<std::string, int> &label_counts);
 
 /**
  * Deletes all samples with specific label from database.
  * Removes entire object class from training data.
  * 
  * @param filename Path to database file
  * @param label Label to delete
  * @return Number of samples deleted, -1 on error
  */
 int deleteLabelFromDatabase(const std::string &filename, const std::string &label);
 
 /**
  * Deletes single sample by row index.
  * Removes specific training sample from database.
  * 
  * @param filename Path to database file
  * @param index Zero-based row index of sample to delete
  * @return 0 on success, -1 on error
  */
 int deleteSampleByIndex(const std::string &filename, int index);
 
 /**
  * Renames all samples with specific label.
  * Changes object class name across all matching samples.
  * Useful for fixing typos or consolidating labels.
  * 
  * @param filename Path to database file
  * @param old_label Current label to rename
  * @param new_label New label name
  * @return Number of samples renamed, -1 on error
  */
 int renameLabelInDatabase(const std::string &filename, 
                           const std::string &old_label,
                           const std::string &new_label);
 
 /**
  * Clears entire database while preserving structure.
  * Removes all training samples but keeps header row.
  * 
  * @param filename Path to database file
  * @return 0 on success, -1 on error
  */
 int clearDatabase(const std::string &filename);
 
 #endif