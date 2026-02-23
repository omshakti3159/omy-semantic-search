import json
import urllib.request
import urllib.error
import time

def index_products():
    print("⏳  Loading products.json...")
    with open('products.json', 'r') as f:
        data = json.load(f)

    products = data['products']
    print(f"📦  Found {len(products)} products. Indexing...")

    url = "http://localhost:8081/api/documents"
    headers = {"Content-Type": "application/json"}
    
    success_count = 0
    
    for p in products:
        # Build a semantically rich blob:
        #  • Lead with the title + tags as the primary anchor phrase
        #  • Follow with the description for detail
        #  • Repeat the tags at the end so the signal isn't drowned out
        tags     = p.get('tags', [])
        tag_str  = ', '.join(tags)
        brand    = p.get('brand', 'Generic')

        # Anchor prefix: "Cucumber is a vegetable, produce, grocery item."
        anchor = f"{p['title']} is a {tag_str}." if tag_str else p['title']

        content = (
            f"{anchor} "
            f"{p['description']} "
            f"Brand: {brand}. Category: {p['category']}."
        )
        if tag_str:
            content += f" Tags: {tag_str}."

        payload = {
            "title": p['title'],
            "content": content,
            "metadata": {
                "price":    p['price'],
                "rating":   p['rating'],
                "brand":    brand,
                "category": p['category'],
                "tags":     tags,
                "image":    p['images'][0] if p.get('images') else ""
            }
        }
        
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers=headers)
            with urllib.request.urlopen(req) as response:
                if response.status in [200, 201]:
                    print(f"✅ Indexed: {p['title']}")
                    success_count += 1
                else:
                    print(f"❌ Failed: {p['title']} - Status {response.status}")
        except urllib.error.HTTPError as e:
             print(f"❌ HTTP Error for {p['title']}: {e.code} - {e.reason}")
        except Exception as e:
             print(f"❌ Error connecting: {e}")
             break
             
    print(f"\n🎉  Indexed {success_count}/{len(products)} documents.")

if __name__ == "__main__":
    # Wait for server to be fully ready if we just started it
    try:
        urllib.request.urlopen("http://localhost:8081/health")
    except:
        print("Waiting for server...")
        time.sleep(2)
        
    index_products()
