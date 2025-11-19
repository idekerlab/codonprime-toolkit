#!/usr/bin/env python3
"""
Generate sample data script to run the pypegpermuter and create sample JSON data
"""
import json
import sys
from pypegpermuter import get_direct, get_from_clinvar

def generate_sample_data():
    """Generate sample data using the get_direct function"""
    print("🧬 Generating CodonPrime sample data...")
    
    # Test parameters based on your mockup
    test_cases = [
        {
            "name": "KRAS_R12D", 
            "identifier": "KRAS",
            "res_number": '12',
            "dest_aa": 'D',
        }
    ]
    
    results = []
    
    for test_case in test_cases:
        print(f"\n🔬 Testing: {test_case['name']}")
        print(f"   Gene: {test_case['identifier']}")
        print(f"   Residue: {test_case['res_number']}")
        print(f"   Target AA: {test_case['dest_aa']}")
        
        try:
            # Call the main function
            raw_results = get_direct(
                test_case['identifier'],
                test_case['res_number'], 
                test_case['dest_aa']
            )
            
            print(f"   ✅ Success! Generated {len(raw_results)} pegRNA designs")
            
            # Transform results to a more usable format
            formatted_results = []
            for i, (original_seq, mutated_seq) in enumerate(raw_results):
                result = {
                    "peg_id": f"{test_case['identifier']}_{test_case['res_number']}_{test_case['dest_aa']}_{i}",
                    "original_sequence": original_seq,
                    "mutated_sequence": mutated_seq,
                    "sequence_length": len(original_seq),
                    "gene": test_case['identifier'],
                    "residue_number": test_case['res_number'],
                    "target_amino_acid": test_case['dest_aa'],
                    "design_index": i
                }
                formatted_results.append(result)
            
            test_result = {
                "test_case": test_case,
                "raw_results_count": len(raw_results),
                "formatted_results": formatted_results,
                "status": "success"
            }
            
        except Exception as e:
            print(f"   ❌ Error: {str(e)}")
            test_result = {
                "test_case": test_case,
                "error": str(e),
                "status": "error"
            }
        
        results.append(test_result)
    
    return results

def main():
    """Main function to run tests and generate JSON"""
    
    # Generate the sample data
    test_results = generate_sample_data()
    
    # Create summary
    summary = {
        "test_summary": {
            "total_tests": len(test_results),
            "successful_tests": len([r for r in test_results if r['status'] == 'success']),
            "failed_tests": len([r for r in test_results if r['status'] == 'error'])
        },
        "test_results": test_results,
        "generated_at": "2024-01-01T00:00:00Z"
    }
    
    # Save to JSON file
    output_file = "sample_data.json"
    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📄 Results saved to: {output_file}")
    print(f"✅ Successful tests: {summary['test_summary']['successful_tests']}")
    print(f"❌ Failed tests: {summary['test_summary']['failed_tests']}")
    
    # Also print a sample of the data
    if summary['test_summary']['successful_tests'] > 0:
        print("\n📋 Sample data structure:")
        successful_result = next(r for r in test_results if r['status'] == 'success')
        if successful_result['formatted_results']:
            sample = successful_result['formatted_results'][0]
            print(json.dumps(sample, indent=2))

if __name__ == "__main__":
    main()
