//========================================================//
//  predictor.c                                           //
//  Source file for the Branch Predictor                  //
//                                                        //
//  Implement the various branch predictors below as      //
//  described in the README                               //
//========================================================//
#include <stdio.h>
#include <math.h>
#include "predictor.h"

//
// TODO:Student Information
//
const char *studentName = "SUJIT SURESH";
const char *studentID = "A69041925";
const char *email = "s8suresh@ucsd.edu";

//------------------------------------//
//      Predictor Configuration       //
//------------------------------------//

// Handy Global for use in output routines
const char *bpName[4] = {"Static", "Gshare",
                         "Tournament", "Custom"};

// define number of bits required for indexing the BHT here.
int ghistoryBits = 15; // Number of bits used for Global History
int localhistoryBits = 10;//10
int pcIndexBits = 9;
int bpType;            // Branch Prediction Type
int verbose;
uint16_t *localht; //pointer for local history
uint8_t *localpht; //pointer for local pattern history
uint8_t *gpht; // pointer for global pattern history
uint8_t *choice; //Choice maker pointer
uint64_t tour_ghistory; //global history for tournament predictor




//------------------------------------//
//      Predictor Data Structures     //
//------------------------------------//
void init_tourn21264() {
  int localht_entries = 1 << pcIndexBits;
  int localpht_entries = 1 << localhistoryBits;
  int gpht_entries = 1 << ghistoryBits;
  int choice_entries = 1 << pcIndexBits;
  
  localht = (uint16_t *) malloc(localht_entries * sizeof(uint16_t));
  localpht = (uint8_t *) malloc(localpht_entries * sizeof(uint8_t));
  gpht = (uint8_t *) malloc(gpht_entries * sizeof(uint8_t));
  choice = (uint8_t *) malloc(choice_entries * sizeof(uint8_t));
  
  for (int i = 0; i<localht_entries;i++){
    localht[i] = 0;
  }
    
  for (int i = 0; i<localpht_entries;i++){
    localpht[i] = WN;
  }
   
  for (int i = 0; i<gpht_entries;i++){
    gpht[i] = WN;
  }
   
  for (int i = 0; i<choice_entries;i++){
    choice[i] = SN;
  }
   
  tour_ghistory = 0;
}

uint8_t tourn21264_predict(uint32_t pc) {
  uint32_t Index_pc = pc & ((1 << pcIndexBits) - 1);
  
  uint32_t local_history = localht[Index_pc];
  uint32_t Index_local = local_history & ((1 << localhistoryBits) - 1);
  
  uint32_t ghbtmsk = (1 << ghistoryBits) - 1;
  uint32_t Index_global = (pc & ghbtmsk) ^ (tour_ghistory & ghbtmsk);
  
  uint8_t local_pred = (localpht[Index_local] >= WT) ? TAKEN : NOTTAKEN;
  uint8_t global_pred = (gpht[Index_global] >= WT) ? TAKEN : NOTTAKEN;
  
  if (choice[Index_pc] >= WT)
    return local_pred;
  else
    return global_pred;
}

void train_tourn21264(uint32_t pc, uint8_t outcome) {
  uint32_t Index_pc = pc & ((1 << pcIndexBits) - 1);
  
  uint32_t local_history = localht[Index_pc];
  uint32_t Index_local = local_history & ((1 << localhistoryBits) - 1);
   
  uint32_t ghbtmsk = (1 << ghistoryBits) - 1;
  uint32_t Index_global = (pc & ghbtmsk) ^ (tour_ghistory & ghbtmsk);
    
  uint8_t local_pred = (localpht[Index_local] >= WT) ? TAKEN : NOTTAKEN;
  uint8_t global_pred = (gpht[Index_global] >= WT) ? TAKEN : NOTTAKEN;
  
  if (local_pred != global_pred) {
    if (local_pred == outcome) {
      if (choice[Index_pc] < ST)
        choice[Index_pc]++;
    }
    else if (global_pred == outcome) {
        if (choice[Index_pc] > SN)
          choice[Index_pc]--;
    }
  }
  
  if (outcome == TAKEN) {
    if (localpht[Index_local] < ST)
      localpht[Index_local]++;
  }
  else {
      if (localpht[Index_local] > SN)
        localpht[Index_local]--;
  }
  
  if (outcome == TAKEN) {
    if (gpht[Index_global] < ST)
      gpht[Index_global]++;
    }
  else {
    if (gpht[Index_global] > SN)
      gpht[Index_global]--;
    }
   
  localht[Index_pc] = ((local_history << 1) | outcome) & ((1 << localhistoryBits) - 1);
  tour_ghistory = ((tour_ghistory<<1)| outcome);
}


#define WEIGHT_BITS 8 // 8 bits per weight
#define HISTORY 30 // history bits
#define NUM_PERCEPTRONS 256 
#define THETA 72 // Theta formula is [1.93h+14] 

typedef int8_t weight_t;        
uint64_t global_history; 

weight_t (*perc_table)[HISTORY + 1];  
        

void init_customhybrid() {
    
    perc_table = (weight_t (*)[HISTORY + 1])malloc(NUM_PERCEPTRONS * (HISTORY + 1) * sizeof(weight_t));// making a 2d array that holds weight of a percptron
    
    for (int i = 0; i < NUM_PERCEPTRONS; i++) {
        for (int j = 0; j <= HISTORY; j++) {
            perc_table[i][j] = 0;// Initialize both bias weight and history weight to 0
        }
    }
    
    global_history = 0;
}

uint8_t customhybrid_predict(uint32_t pc) {
    uint32_t index = (pc ^ (pc >> 2) ^ (pc >> 9)) & (NUM_PERCEPTRONS - 1);//PC hash
    
    weight_t *weights = perc_table[index];//access weight of a certain perceptron
    
    int output = weights[0];  //perceptron of this branch
    
    for (int i = 0; i < HISTORY; i++) {
        int history_bit = (global_history >> i) & 1;//records the history
        int xi = history_bit ? 1 : -1;//convert 1 and 0 to 1 and -1 for T NT
        output += xi * weights[i + 1];// output = w0 + Σ(xi * wi)
    }
    
    return (output >= 0) ? TAKEN : NOTTAKEN;//Predicts taken if the output is gretater than 0 
}

void customhybrid_train(uint32_t pc, uint8_t outcome) {
    uint32_t index = (pc ^ (pc >> 2) ^ (pc >> 9)) & (NUM_PERCEPTRONS - 1);//PC hash
    
    weight_t *weights = perc_table[index];//perceptron of this branch
  
    int output = weights[0];//bias weight
    for (int i = 0; i < HISTORY; i++) {
        int history_bit = (global_history >> i) & 1;//records the history
        int xi = history_bit ? 1 : -1;//convert 1 and 0 to 1 and -1 for T NT
        output += xi * weights[i + 1];// output = w0 + Σ(xi * wi)
    }
    
    int prediction = (output >= 0) ? 1 : 0;//0 and 1
    int correct = (prediction == outcome);//Checks condition for training
    
    if (!correct || (output >= 0 ? output : -output) <= THETA) {//check if its either mispredict or below threhold thrta

        int target = outcome ? 1 : -1;
        
        if (weights[0] < 127 && target == 1) {//checks 8 bit length and update weights
            weights[0]++;
        } else if (weights[0] > -128 && target == -1) {
            weights[0]--;
        }
        
        for (int i = 0; i < HISTORY; i++) {
            int history_bit = (global_history >> i) & 1;
            int xi = history_bit ? 1 : -1;//loop history to get T or NT
            
            if (target == xi) {// compare global history and taget mathc
                if (weights[i + 1] < 127) {
                    weights[i + 1]++;
                }
            } else {
                if (weights[i + 1] > -128) {
                    weights[i + 1]--;
                }
            }
        }
    }
    
    // Update ghr
    global_history = ((global_history << 1) | outcome) & ((1ULL << HISTORY) - 1);
}


//
// gshare
uint8_t *bht_gshare;// pointer variable
uint64_t ghistory;
//------------------------------------//
//        Predictor Functions         //
//------------------------------------//

// Initialize the predictor
//

// gshare functions
void init_gshare()
{
  int bht_entries = 1 << ghistoryBits;
  bht_gshare = (uint8_t *)malloc(bht_entries * sizeof(uint8_t));
  int i = 0;
  for (i = 0; i < bht_entries; i++)
  {
    bht_gshare[i] = WN;
  }
  ghistory = 0;
}

uint8_t gshare_predict(uint32_t pc)
{
  // get lower ghistoryBits of pc. Unsigned 32-bit integer- uint32 pv
  uint32_t bht_entries = 1 << ghistoryBits; //Shift left one place to store new bht entry of 32 bits
  uint32_t pc_lower_bits = pc & (bht_entries - 1); //keep the lower 15 bits of pc
  uint32_t ghistory_lower_bits = ghistory & (bht_entries - 1); // keep lower bits of ghistory
  uint32_t index = pc_lower_bits ^ ghistory_lower_bits; // XOR the ghistory and pc gotten
  switch (bht_gshare[index])
  {
  case WN:
    return NOTTAKEN;
  case SN:
    return NOTTAKEN;
  case WT:
    return TAKEN;
  case ST:
    return TAKEN;
  default:
    printf("Warning: Undefined state of entry in GSHARE BHT!\n");
    return NOTTAKEN;
  }
}

void train_gshare(uint32_t pc, uint8_t outcome)
{
  // get lower ghistoryBits of pc
  uint32_t bht_entries = 1 << ghistoryBits;
  uint32_t pc_lower_bits = pc & (bht_entries - 1);
  uint32_t ghistory_lower_bits = ghistory & (bht_entries - 1);
  uint32_t index = pc_lower_bits ^ ghistory_lower_bits;

  // Update state of entry in bht based on outcome
  switch (bht_gshare[index])
  {
  case WN:
    bht_gshare[index] = (outcome == TAKEN) ? WT : SN;
    break;
  case SN:
    bht_gshare[index] = (outcome == TAKEN) ? WN : SN;
    break;
  case WT:
    bht_gshare[index] = (outcome == TAKEN) ? ST : WN;
    break;
  case ST:
    bht_gshare[index] = (outcome == TAKEN) ? ST : WT;
    break;
  default:
    printf("Warning: Undefined state of entry in GSHARE BHT!\n");
    break;
  }

  // Update history register
  ghistory = ((ghistory << 1) | outcome);
}

void cleanup_gshare()
{
  free(bht_gshare);
}

void init_predictor()
{
  switch (bpType)
  {
  case STATIC:
    break;
  case GSHARE:
    init_gshare();
    break;
  case TOURNAMENT:
    init_tourn21264();
    break;
  case CUSTOM:
    init_customhybrid();
    break;
  default:
    break;
  }
}

// Make a prediction for conditional branch instruction at PC 'pc'
// Returning TAKEN indicates a prediction of taken; returning NOTTAKEN
// indicates a prediction of not taken
//
uint32_t make_prediction(uint32_t pc, uint32_t target, uint32_t direct)
{

  // Make a prediction based on the bpType
  switch (bpType)
  {
  case STATIC:
    return TAKEN;
  case GSHARE:
    return gshare_predict(pc);
  case TOURNAMENT:
    return tourn21264_predict(pc);
  case CUSTOM:
    return customhybrid_predict(pc);
  default:
    break;
  }

  // If there is not a compatable bpType then return NOTTAKEN
  return NOTTAKEN;
}

// Train the predictor the last executed branch at PC 'pc' and with
// outcome 'outcome' (true indicates that the branch was taken, false
// indicates that the branch was not taken)
//

void train_predictor(uint32_t pc, uint32_t target, uint32_t outcome, uint32_t condition, uint32_t call, uint32_t ret, uint32_t direct)
{
  if (condition)
  {
    switch (bpType)
    {
    case STATIC:
      return;
    case GSHARE:
      return train_gshare(pc, outcome);
    case TOURNAMENT:
      return train_tourn21264(pc, outcome);;
    case CUSTOM:
      return customhybrid_train(pc, outcome);
    default:
      break;
    }
  }
}